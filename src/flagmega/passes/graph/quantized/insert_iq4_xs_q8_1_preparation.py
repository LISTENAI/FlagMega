# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Insert dynamic Q8_1 preparation at the original activation boundary."""
from collections import defaultdict
from dataclasses import replace

from flagmega.errors import IRVerificationError
from flagmega.ir import VectorType
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.formats.block_formats import get_block_format_trait
from flagmega.ir.formats.iq4_xs_q8_1 import ABI, INTERFACE, NUM, NUMERICAL_PROFILE, PLAN, SCHEMA
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.rules.neutral.helpers.utility import make_node


class InsertIQ4Q8Preparation:
    def __init__(self, *, share_same_source=False, projection_shapes=None, qualified_variant=None):
        self.share_same_source = share_same_source
        self.projection_shapes = projection_shapes
        self.qualified_variant = qualified_variant

    def __call__(self, module):
        if any(n.op == "math.q8_1_prepare" for n in module.nodes):
            raise IRVerificationError("Q8 insertion requires fresh pre-insertion IR.")
        original = module.node_map
        result = []
        origins = []
        tokens = module.metadata.get("tokens_per_call", 1)
        scopes = defaultdict(list)
        prepares = {}
        if self.share_same_source:
            for function in module.functions:
                for member in function_nodes(module, function):
                    scopes[member.id].append(function.name)
        for node in module.nodes:
            glu = node.op == "nn.matmul_glu" and node.attrs.get("gate_weight_encoding") == "IQ4_XS"
            linear = (
                node.op in ("math.block_scaled_matmul", "nn.interleaved_projection")
                and node.attrs.get("weight_encoding") == "IQ4_XS"
            )
            encoding = node.attrs.get("gate_weight_encoding" if glu else "weight_encoding")
            trait = get_block_format_trait(encoding)
            if not (glu or linear) or trait is None or not trait.supports_int8_dp4a:
                result.append(node)
                continue
            source=original[node.inputs[0]]
            t=tensor_of(source.type)
            weight=original[node.inputs[1]]
            k=t.shape[1].fixed_value if t.rank == 2 else None
            n=tensor_of(weight.type).shape[0].fixed_value
            inter=node.op=='nn.interleaved_projection'
            if inter and any(isinstance(dtype, VectorType) and dtype.lanes != (8,)
                             for dtype in (tensor_of(field).dtype for field in node.type.fields)):
                result.append(node)
                continue
            match = self._verify_q8_projection_geometry(t, tokens, result, node, inter, glu, n, k)
            if match is None:
                continue
            rows, = match
            if (
                node.attrs.get("native_compute_profile", "f32") != "f32"
                or node.attrs.get("activation_quantization", "none") != "none"
            ):
                # Existing quantized contracts own their activation boundary.
                result.append(node)
                continue
            if glu and (
                node.attrs.get("up_weight_encoding") != "IQ4_XS"
                or node.attrs.get("gate_clamp_max") is not None
                or node.attrs.get("up_clamp") is not None
            ):
                raise IRVerificationError("Q8 GLU requires frozen IQ4 gate/up order and no clamp.", node_id=node.id)
            # The static token bucket may widen the activation rows; the feature
            # axis, the weight operands and every rounding contract stay frozen.
            if rows is None or rows != tokens or isinstance(t.dtype, VectorType):
                raise IRVerificationError('Pre-vectorization Q8 source must be original ready scalar.',node_id=node.id)
            scope = tuple(scopes[node.id])
            share_key = (scope, source.id) if self.share_same_source and scope else ((), node.id)
            version=f'{source.id}:current-call-step/rewrite-every-replay:{node.id}'
            common=dict(graph_schema=SCHEMA,plan_hash=PLAN,numerical_profile=NUMERICAL_PROFILE,numerical_profile_hash=NUM,
                        native_interface=INTERFACE,q8_abi=ABI,logical_k=k,padded_k=32*((k+31)//32),group_count=(k+31)//32,
                        group_size=32,record_bytes=36,source_dtype=t.dtype.value,source_version_key=version)
            md={**node.metadata,'iq4_q8_origin_id':node.id,'iq4_q8_source_ssa':source.id,
                'iq4_q8_original_result_type':str(node.type),
                'iq4_q8_sharing':'same-source' if self.share_same_source else 'unshared-337',
                'iq4_q8_original_source_type':str(source.type),'iq4_q8_ready_publication':source.id}
            prep = prepares.get(share_key)
            if prep is None:
                prep=make_node('math.q8_1_prepare',node.id+'.q8_prepare',(source,),common,md)
                prepares[share_key] = prep
                result.append(prep)
            else:
                common['source_version_key'] = prep.attrs['source_version_key']
            if inter:
                dtype='bfloat16'
                lanes=((8,),(8,))
            else:
                out=tensor_of(node.type)
                dtype=out.dtype.elem_type.value if isinstance(out.dtype,VectorType) else out.dtype.value
                lanes=out.dtype.lanes if isinstance(out.dtype,VectorType) else ()
            attrs={**common,'weight_encoding':'IQ4_XS','weight_block_n':node.attrs['weight_block_n'],
                   'weight_block_k':node.attrs['weight_block_k'],'output_data_type':dtype,'output_lanes':lanes,'logical_n':n}
            if inter:
                attrs["feature_shape"] = node.attrs["feature_shape"]
            inputs = (
                (prep, *(original[i] for i in (node.inputs[1], node.inputs[3], node.inputs[2], node.inputs[4])))
                if glu
                else (prep, *(original[i] for i in node.inputs[1:]))
            )
            op = (
                "nn.iq4_xs_q8_1_glu"
                if glu
                else "nn.iq4_xs_q8_1_interleaved_projection"
                if inter
                else "math.iq4_xs_q8_1_matmul"
            )
            new = make_node(op, node.id + ".q8" if inter else node.id, inputs, attrs, md)
            if inter:
                new = _prepare_interleaved_q8_call(result, md, node, new)
            if new.type!=node.type:
                raise IRVerificationError('Q8 rewrite changed original result type.',node_id=node.id)
            result.append(new)
            origins.append(node.id)
        if not origins:
            return module
        return replace(module,nodes=tuple(result),metadata={**module.metadata,'iq4_q8_insertion':
            {'schema':SCHEMA,'plan_hash':PLAN,'numerical_profile_hash':NUM,'origins':origins,
             'sharing':'same-source' if self.share_same_source else 'unshared',
             'launch_credit':len(origins)-len(prepares)}})

    def _verify_q8_projection_geometry(self, t, tokens, result, node, inter, glu, n, k):
        rows = t.shape[0].value if t.rank == 2 else None
        if ((self.projection_shapes is not None or self.qualified_variant is not None)
                and (rows is None or not 1 <= rows <= 6 or rows != tokens or isinstance(t.dtype, VectorType))):
            result.append(node)
            return
        if self.projection_shapes is not None:
            output = tensor_of(node.type.fields[0] if inter else node.type)
            dtype = output.dtype.elem_type if isinstance(output.dtype, VectorType) else output.dtype
            if (glu or dtype.value != "bfloat16" or not inter and n is not None and n >= 65536
                    or not self.projection_shapes(n, k, 2 if inter else 0, rows=rows,
                                                  head_dim=node.attrs.get("feature_shape", (0, 256))[1])):
                result.append(node)
                return
        if self.qualified_variant is not None:
            family = "iq4_q8_glu" if glu else "iq4_q8_interleaved" if inter else "iq4_q8_projection"
            output = node.type.fields[0] if inter else node.type
            dtype = tensor_of(output).dtype
            dtype = dtype.elem_type if isinstance(dtype, VectorType) else dtype
            if (self.qualified_variant(family, k, n, dtype.value, rows=rows,
                                       head_dim=node.attrs.get("feature_shape", (0, 256))[1]) is None
                    or (glu and node.attrs.get("up_weight_encoding") != "IQ4_XS")):
                result.append(node)
                return
        return (rows,)


def _prepare_interleaved_q8_call(result, md, node, new):
    # Preserve the original public result at insertion; full packing
    # cancels these storage views against original field lane demands.
    result.append(new)
    fields=[]
    for index in range(2):
        field=make_node('builtin.get_item',new.id+f'.field{index}',(new,),{'index':index},md)
        result.append(field)
        old=tensor_of(node.type.fields[index])
        if not isinstance(old.dtype,VectorType):
            field=make_node('tensors.unpack',field.id+'.scalar',(field,),{'axes':(2,)},md)
            result.append(field)
        elif old != tensor_of(new.type.fields[index]):
            raise IRVerificationError('Original Q field has unsupported lane contract.',node_id=node.id)
        fields.append(field)
    new=make_node('builtin.tuple',node.id,tuple(fields),{},md)
    return new

def insert_iq4_q8_preparation(module, *, qualified_variant=None, projection_shapes=None):
    return InsertIQ4Q8Preparation(
        share_same_source=qualified_variant is not None or projection_shapes is not None,
        projection_shapes=projection_shapes,
        qualified_variant=qualified_variant,
    )(module)
