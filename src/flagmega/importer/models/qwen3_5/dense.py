# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense Qwen3.5 text decode with native packed GGUF projection weights."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.core.model_metadata import DENSE_GDN_MODEL_TYPE
from flagmega.importer.core.ragged import DEFAULT_RAGGED_BATCH, RaggedBatch
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.importer.models.qwen3_5.common import Qwen35Layer0Importer, Qwen35LayerConfig, _positive_int
from flagmega.ir import DType, F, Module, TupleType, VectorType, effect, tensor_type, verify_module
from flagmega.ir.schemas.decode_geometry import has_ordinary_decode_geometry
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


def rms_norm(value, weight, epsilon, *, name, zero_bias=None):
    wide = F.tensors.cast(value, 'float32')
    scale = F.tensors.cast(weight, 'float32')
    scale = F.math.add(scale, F.builtin.splat_const(scale.type, 1.0))
    stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
    bias = F.builtin.splat_const(scale.type, 0.0) if zero_bias is None else zero_bias
    return F.nn.norm_apply(value, stats, scale, bias, axis=-1, epsilon=epsilon, use_mean=False,
                           round_before_scale=False, output_dtype='bfloat16', name=name)


@dataclass(frozen=True)
class Qwen35DenseConfig(Qwen35LayerConfig):
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    layer_types: tuple[str, ...]

    @property
    def query_size(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self):
        return self.num_key_value_heads * self.head_dim

    @classmethod
    def parse(cls, source):
        base = Qwen35Layer0Importer._parse_config(source, allow_unquantized=True)
        text = source.get('text_config', source)
        heads = _positive_int(text, 'num_attention_heads')
        kv_heads = _positive_int(text, 'num_key_value_heads')
        dim = _positive_int(text, 'head_dim')
        rope = text.get('rope_parameters', {})
        fraction = float(rope.get('partial_rotary_factor', text.get('partial_rotary_factor', 0.25)))
        theta = float(rope.get('rope_theta', text.get('rope_theta', 10000000.0)))
        rotary = dim * fraction
        kinds = tuple(text['layer_types'])
        if len(kinds) != base.num_hidden_layers or any(k not in ('linear_attention', 'full_attention') for k in kinds):
            raise ImporterError('Dense Qwen3.5 layer_types must describe every decoder layer.')
        if heads % kv_heads or not 0 < rotary <= dim or not rotary.is_integer() or int(rotary) % 2:
            raise ImporterError('Invalid dense Qwen3.5 attention heads or rotary dimension.')
        if not math.isfinite(theta) or theta <= 0 or not math.isfinite(base.epsilon) or base.epsilon <= 0:
            raise ImporterError('Dense Qwen3.5 RoPE theta and RMSNorm epsilon must be finite and positive.')
        if text.get('attention_bias', False) or text.get('hidden_act', 'silu') != 'silu':
            raise ImporterError('Dense Qwen3.5 requires bias-free projections and SiLU.')
        return cls(**vars(base), num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=dim,
                   rotary_dim=int(rotary), rope_theta=theta, layer_types=kinds)

    def weight_shapes(self, kind):
        h, i = self.hidden_size, self.intermediate_size
        result = {
            'input_layernorm.weight': (h, ), 'post_attention_layernorm.weight': (h, ), 'mlp.gate_proj.weight': (i, h),
            'mlp.up_proj.weight': (i, h), 'mlp.down_proj.weight': (h, i)
        }
        if kind == 'linear_attention':
            result.update({
                'linear_attn.in_proj_qkv.weight': (self.conv_dim, h), 'linear_attn.in_proj_z.weight':
                (self.value_dim, h), 'linear_attn.in_proj_b.weight': (self.num_value_heads,
                                                                      h), 'linear_attn.in_proj_a.weight':
                (self.num_value_heads, h), 'linear_attn.conv1d.weight': (self.conv_dim, 1, self.conv_kernel_size),
                'linear_attn.A_log': (self.num_value_heads, ), 'linear_attn.dt_bias': (self.num_value_heads, ),
                'linear_attn.norm.weight': (self.value_head_dim, ), 'linear_attn.out_proj.weight': (h, self.value_dim)
            })
        else:
            result.update({
                'self_attn.q_proj.weight': (2 * self.query_size, h), 'self_attn.k_proj.weight': (self.kv_size, h),
                'self_attn.v_proj.weight': (self.kv_size, h), 'self_attn.q_norm.weight': (self.head_dim, ),
                'self_attn.k_norm.weight': (self.head_dim, ), 'self_attn.o_proj.weight': (h, self.query_size)
            })
        return result


class Qwen35DenseImporter:

    def __init__(self, checkpoint, *, revision=None, layers=None, block_size=256, num_blocks=16,
                 batch: RaggedBatch = DEFAULT_RAGGED_BATCH, _fixed_tokens=None,
                 _mtp=False, _mtp_kv_sync=False, _mtp_hidden_lanes=1, _expose_hidden=False,
                 _expose_gdn_trace=False, _gdn_out_of_place=False):
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.config = Qwen35DenseConfig.parse(self.checkpoint.config)
        quant = self.checkpoint.config.get("quantization_config", {})
        if quant.get("quant_method") not in (None, "gguf"):
            raise ImporterError("Complete dense Qwen3.5 supports BF16 and native GGUF weights.")
        self.revision = revision
        self.batch = batch if _fixed_tokens is None else None
        self.tokens = batch.tokens if self.batch is not None else _fixed_tokens
        self.token_leading = self.tokens if self.batch is None else -1
        self.block_size = block_size
        self.num_blocks = num_blocks
        c = self.config
        self.mtp = _mtp
        self.mtp_kv_sync = _mtp and _mtp_kv_sync
        self.mtp_hidden_lanes = _mtp_hidden_lanes
        self.expose_hidden = _expose_hidden and not _mtp
        self.expose_gdn_trace = _expose_gdn_trace
        self.gdn_out_of_place = _gdn_out_of_place
        if (_expose_gdn_trace or _gdn_out_of_place) and (
            _mtp or self.batch is not None or self.tokens not in range(2, 7)
        ):
            raise ImporterError(
                "GDN traces and separate state banks require a target verifier with 2 to 6 fixed token rows."
            )
        if self.mtp_kv_sync and (self.batch is not None or self.tokens not in range(1, 7)):
            raise ImporterError('MTP KV synchronization requires 1 to 6 fixed token rows.')
        if type(_mtp_hidden_lanes) is not int or _mtp_hidden_lanes not in (1, 8) or c.hidden_size % _mtp_hidden_lanes:
            raise ImporterError('MTP hidden input lanes must be one or eight and divide hidden_size.')
        if _mtp:
            if self.checkpoint.config.get('gguf', {}).get('architecture') != 'qwen35':
                raise ImporterError('MTP currently requires qwen35 GGUF.')
            if self.checkpoint.config.get('gguf', {}).get('nextn_predict_layers') != 1:
                raise ImporterError('Qwen3.5 MTP requires exactly one nextn prediction layer.')
            self.config = c = replace(c, layer_types=(*c.layer_types, 'full_attention'))
            layers = (c.num_hidden_layers,)
        self.layers = tuple(range(c.num_hidden_layers)) if layers is None else tuple(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers) or any(
                type(i) is not int or not 0 <= i < c.num_hidden_layers + int(_mtp) for i in self.layers):
            raise ImporterError('Dense Qwen3.5 requested layer indices are invalid.')
        prefixes = [p for p in ('model.language_model.', 'model.') if p + 'embed_tokens.weight' in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError('Dense Qwen3.5 checkpoint requires an unambiguous embedding namespace.')
        self.model_prefix = prefixes[0]
        counts = Counter(c.layer_types[i] for i in self.layers)
        recurrent = {} if self.batch is None else self.batch.recurrent_options
        paged = {} if self.batch is None else self.batch.paged_options
        self.gdn_config = GatedDeltaNetStateConfig(max(1,
                                                       counts['linear_attention']), c.num_key_heads, c.num_value_heads,
                                                   c.key_head_dim, c.value_head_dim, c.conv_kernel_size, c.hidden_size,
                                                   **recurrent)
        self.paged_config = PagedAttentionStateConfig(max(1, counts['full_attention']), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks, **paged)

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f'Tensor {key!r} requires shape {shape}, got {info.shape}.')
        if info.quant_type not in (None, 'IQ4_XS', 'Q4_K', 'Q4_0', 'Q8_0'):
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def import_module(self):
        c = self.config
        tokens, leading = self.tokens, self.token_leading
        metadata = {
            'architecture': 'Qwen3_5ForConditionalGeneration', 'model_type': DENSE_GDN_MODEL_TYPE,
            'scope': 'text-decoder', 'revision': self.revision,
            'model_prefix': self.model_prefix, 'num_hidden_layers': len(self.layers), 'source_num_hidden_layers':
            c.num_hidden_layers, 'imported_layer_indices': self.layers, 'layer_types': tuple(c.layer_types[i]
                                                                                             for i in self.layers),
            'hidden_size': c.hidden_size, 'vocab_size': c.vocab_size, 'numerical_contract': 'nncase'
        }
        if self.gdn_out_of_place:
            metadata['gdn_out_of_place'] = True
        if self.mtp:
            metadata.update(scope='mtp-draft',
                            numerical_contract='nncase', hidden_output='post-shared-head-norm',
                            hidden_input_lanes=self.mtp_hidden_lanes)
        if self.mtp_kv_sync:
            metadata.update(hidden_output='rotary-key', mtp_kv_only=True)
        if self.expose_hidden:
            metadata.update(hidden_output='post-final-norm')
        if self.expose_gdn_trace:
            metadata.update(gdn_trace='qkv-projection-input')
        if self.batch is not None:
            metadata["shape_bucket"] = self.batch.declaration()
        graph = _Qwen35DenseGraph(self, tokens, leading, metadata=metadata).build()
        if (self.batch is not None and not self.mtp
                and self.checkpoint.config.get("gguf", {}).get("nextn_predict_layers") == 1):
            draft = Qwen35DenseImporter(
                self.checkpoint, revision=self.revision, block_size=self.block_size, num_blocks=self.num_blocks,
                batch=self.batch, _mtp=True,
            ).import_module()
            graph = _attach_mtp_entry(graph, draft)
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


def _attach_mtp_entry(module, draft):
    """Add the NextN graph while retaining one node per shared weight."""
    shared = {(node.attrs["key"], node.type): node.id for node in module.nodes if node.op == "builtin.weight"}
    names = {function.name: ("mtp_draft" if function.name == draft.entry else "mtp_" + function.name)
             for function in draft.functions}
    ids = {}
    nodes = list(module.nodes)
    for node in draft.nodes:
        key = (node.attrs.get("key"), node.type)
        if node.op == "builtin.weight" and key in shared:
            ids[node.id] = shared[key]
            continue
        attrs = node.attrs if node.op != "builtin.call" else {**node.attrs, "callee": names[node.attrs["callee"]]}
        metadata = node.metadata
        if "function_parameter" in metadata:
            metadata = {**metadata, "function_parameter": names[metadata["function_parameter"]]}
        ids[node.id] = "mtp_" + node.id
        nodes.append(replace(node, id=ids[node.id], inputs=tuple(ids[value] for value in node.inputs),
                             attrs=attrs, metadata=metadata))
    functions = tuple(replace(
        function, name=names[function.name], parameters=tuple(ids[value] for value in function.parameters),
        outputs=tuple(ids[value] for value in function.outputs),
    ) for function in draft.functions)
    return replace(module, nodes=tuple(nodes), functions=(*module.functions, *functions),
                   metadata={**module.metadata, "model_entries": (module.entry, "mtp_draft")})


class _Qwen35DenseGraph(Module):
    def __init__(self, importer, tokens, leading, *, metadata):
        super().__init__(dialect="high_level", stage="imported", entry="main", metadata=metadata)
        self._c = importer.config
        self._importer = importer
        self._leading = leading
        self._tokens = tokens

    def weight_at(self, key, shape, *, group=None):
        importer = self._importer
        info = importer.info(key, shape)
        return self.weight(key, info.storage_type, key=key, source=info.source, id='w_' + key.replace('.', '_'),
                           metadata={} if group is None else {'rdata_group': group})

    def project(self, value, weights, infos, key, *, name, output_dtype=None):
        encoding = infos[key].quant_type
        if encoding is None:
            return F.math.matmul(value, weights[key], transpose_b=True, output_data_type=output_dtype,
                                 name=name)
        n, k = infos[key].shape
        scale = F.builtin.splat_const(tensor_type('float32', ((n + 127) // 128, (k + 127) // 128)), 1.0)
        return F.math.block_scaled_matmul(value, weights[key], scale, weight_block_n=128, weight_block_k=128,
                                          weight_encoding=encoding, output_data_type=output_dtype, name=name)

    def linear_attention(self, value, state, layer_id, weights, infos, name, state_out=None):
        c = self._c
        importer = self._importer
        def p(key, x=value):
            return self.project(x, weights, infos, 'linear_attn.' + key + '.weight', name=name +
                '_' + key)
        view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
        view_out = (F.nn.gated_delta_net_state_slice(state_out, layer_id, name=name + '_state_out_view')
                    if state_out is not None else None)
        qkv = p('in_proj_qkv')
        conv = F.nn.gated_delta_net_convolution(qkv, view, weights['linear_attn.conv1d.weight'], view_out,
                                                conv_kernel_size=c.conv_kernel_size, name=name + '_convolution')
        convolved = F.tensors.get_item(conv, 0, name=name + '_conv_0')
        updated = (view if view_out is not None else F.tensors.get_item(conv, 1, name=name + '_conv_1'))
        encodings = {
            part + '_weight_encoding': infos['linear_attn.in_proj_' + part + '.weight'].quant_type
            for part in ('b', 'a')
            if infos['linear_attn.in_proj_' + part + '.weight'].quant_type is not None
        }
        recurrent = F.nn.gated_delta_net_recurrent_core(
            updated,
            convolved,
            p("in_proj_z"),
            value,
            weights["linear_attn.in_proj_b.weight"],
            weights["linear_attn.in_proj_a.weight"],
            weights["linear_attn.A_log"],
            weights["linear_attn.dt_bias"],
            weights["linear_attn.norm.weight"],
            view_out,
            num_key_heads=c.num_key_heads,
            num_value_heads=c.num_value_heads,
            key_head_dim=c.key_head_dim,
            value_head_dim=c.value_head_dim,
            epsilon=c.epsilon,
            value_head_order=importer.checkpoint.config.get("gguf", {}).get("value_head_order", "grouped"),
            **encodings,
            name=name + "_recurrent",
        )
        output = p("out_proj", F.tensors.get_item(recurrent, 0))
        return (
            output,
            state if state_out is None else state_out,
            (qkv, value) if importer.expose_gdn_trace else (),
        )

    def full_attention(
        self, value, state, layer_id, advance, cosine, sine, weights, infos, name, key_bias=None
    ):
        c = self._c
        importer = self._importer
        leading = self._leading
        def p(key):
            return self.project(value, weights, infos, 'self_attn.' + key + '_proj.weight', name=name + '_'
                + key)
        if not importer.mtp_kv_sync:
            # Qwen stores [query, gate] rows interleaved per head.
            qg = F.tensors.reshape(p('q'), (leading, c.num_attention_heads, 2, c.head_dim))
            query, gate = (F.tensors.reshape(F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)),
                                             (leading, c.num_attention_heads, c.head_dim))
                           for i in (0, 1))
        key, val = (F.tensors.reshape(p(part), (leading, c.num_key_value_heads, c.head_dim))
                    for part in ('k', 'v'))
        if not importer.mtp_kv_sync:
            query = rms_norm(query, weights['self_attn.q_norm.weight'], c.epsilon, name=name + '_q_norm')
        key = rms_norm(key, weights['self_attn.k_norm.weight'], c.epsilon,
                       name=name + '_k_norm', zero_bias=key_bias)
        if not importer.mtp_kv_sync:
            query = F.nn.rope(query, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_q_rope')
        key = F.nn.rope(key, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_k_rope')
        if not importer.mtp_kv_sync:
            packed_q = F.tensors.pack(query, 8, axis=-1)
        packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (key, val))
        no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
        layout = ('seq', 'head', 'dim')
        state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                     layout=layout)
        state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                     layout=layout)
        if importer.mtp_kv_sync:
            return key, state
        attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout,
                                        hidden_size=c.query_size)
        gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
        gated = F.tensors.reshape(gated, (leading, c.query_size))
        output = self.project(gated, weights, infos, 'self_attn.o_proj.weight', name=name + '_attention_output')
        return output, state

    def decoder(self, kind, infos, state_type, rotary_type, index):
        c = self._c
        importer = self._importer
        tokens = self._tokens
        name = 'decode_' + ('linear' if kind == 'linear_attention' else 'attention') + '_' + str(index)
        params = []

        def parameter(key, value_type):
            node = self.input(key, value_type, id=name + '_' + key.replace('.', '_'),
                              metadata={'function_parameter': name})
            params.append(node)
            return node

        hidden = parameter('hidden', tensor_type('bfloat16', (tokens, c.hidden_size)))
        state = parameter('state', state_type)
        layer_id = parameter('layer_id', tensor_type('int32', ()))
        state_out = (parameter('state_out', state_type)
                     if kind == 'linear_attention' and importer.gdn_out_of_place else None)
        if kind == 'full_attention':
            advance = (parameter('advance_sequence', tensor_type('bool', ())) if importer.batch is None
                       else F.builtin.scalar_const(tensor_type('bool', ()), False))
            cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
            key_bias = None
            if importer.mtp_kv_sync:
                # A literal at the call site keeps the +0 bias off the readonly pool.
                zero = parameter('key_bias', tensor_type('float32', ()))
                key_bias = F.tensors.broadcast_to(zero, shape=(1,))
        weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
        normalized = rms_norm(hidden, weights['input_layernorm.weight'], c.epsilon, name=name + '_input_norm')
        trace = ()
        if kind == 'linear_attention':
            attention, updated, trace = self.linear_attention(normalized, state, layer_id, weights, infos,
                                                              name, state_out)
        else:
            attention, updated = self.full_attention(normalized, state, layer_id, advance, cosine, sine,
                                                     weights, infos, name, key_bias)
        if importer.mtp_kv_sync:
            self.function(name, params, (attention, updated),
                          attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
            return name, tuple(infos), ()
        residual = F.math.add(hidden, attention, name=name + '_attention_residual')
        normalized = rms_norm(residual, weights['post_attention_layernorm.weight'], c.epsilon,
                              name=name + '_post_norm')
        gate_key, up_key = 'mlp.gate_proj.weight', 'mlp.up_proj.weight'
        if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
            scale = F.builtin.splat_const(
                tensor_type('float32', ((c.intermediate_size + 127) // 128, (c.hidden_size + 127) // 128)), 1.0)
            mlp = F.nn.matmul_glu(normalized, weights[gate_key], weights[up_key], scale, scale,
                                  activation='silu', weight_block_n=128, weight_block_k=128,
                                  gate_weight_encoding=infos[gate_key].quant_type,
                                  up_weight_encoding=infos[up_key].quant_type, name=name + '_mlp_gate_up')
        else:
            gate = self.project(normalized, weights, infos, gate_key, name=name + '_mlp_gate')
            up = self.project(normalized, weights, infos, up_key, name=name + '_mlp_up')
            mlp = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
        mlp = self.project(mlp, weights, infos, 'mlp.down_proj.weight', name=name + '_mlp_down')
        output = F.math.add(residual, mlp, name=name + '_output')
        self.function(name, params, (output, updated, *trace),
                      attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
        return name, tuple(infos), tuple(value.type for value in trace)

    def forward(self):
        c = self._c
        importer = self._importer
        tokens = self._tokens
        ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
        positions = self.input('positions', ids.type, id='positions') if importer.batch is not None else None
        logits_indices = (self.input('logits_indices', tensor_type('int32', (importer.batch.logits_rows,)),
                                     id='logits_indices') if importer.batch is not None else None)
        token_parameters = (ids, positions, logits_indices) if importer.batch is not None else (ids,)
        entry_gdn = gdn = (self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
                           if not importer.mtp else None)
        entry_gdn_out = gdn_out = (
            self.input('gated_delta_net_state_out', importer.gdn_config.ref_type, id='gdn_state_out')
            if importer.gdn_out_of_place else None
        )
        entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                         id='paged_state')
        emb_key = importer.model_prefix + 'embed_tokens.weight'
        mtp_prefix = f'{importer.model_prefix}layers.{c.num_hidden_layers}.nextn.'
        if importer.mtp and mtp_prefix + 'embed_tokens.weight' in importer.checkpoint.keys:
            emb_key = mtp_prefix + 'embed_tokens.weight'
        emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
        embedding = self.weight_at(emb_key, emb_info.shape)
        attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
        hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
        if importer.mtp:
            hidden, h_input = self._build_mtp_input_state(importer, tokens, c, mtp_prefix, hidden)
        rotary = F.nn.rotary_embedding(
            hidden, paged if positions is None else positions, head_dim=c.rotary_dim, theta=c.rope_theta,
            name='position_embeddings',
        )
        cosine, sine = F.tensors.get_items(rotary, 0, 1, name_prefix='main_rotary')
        counts = Counter(c.layer_types[i] for i in importer.layers)
        indices, decoders = Counter(), {}
        traces = []
        for layer in importer.layers:
            kind = c.layer_types[layer]
            shapes = c.weight_shapes(kind)
            if importer.mtp_kv_sync:
                shapes = {key: shape for key, shape in shapes.items()
                          if not key.startswith(('mlp.', 'post_attention_layernorm.', 'self_attn.o_proj.',
                                                 'self_attn.q_proj.', 'self_attn.q_norm.'))}
            prefix = f'{importer.model_prefix}layers.{layer}.'
            infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
            signature = (kind,
                         tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()))
            state = gdn if kind == 'linear_attention' else paged
            if signature not in decoders:
                decoders[signature] = self.decoder(kind, infos, state.type, cosine.type, len(decoders))
            name, keys, trace_types = decoders[signature]
            local_layer = indices[kind]
            indices[kind] += 1
            weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys}
            args = [hidden, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
            if kind == 'full_attention':
                if importer.batch is None:
                    args.append(F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind]))
                args.extend((cosine, sine))
                if importer.mtp_kv_sync:
                    args.append(F.builtin.scalar_const(tensor_type('float32', ()), 0.0))
            elif gdn_out is not None:
                args.append(gdn_out)
            args.extend(weights[key] for key in keys)
            hidden_type = (tensor_type('bfloat16', (tokens, c.num_key_value_heads, c.head_dim))
                           if importer.mtp_kv_sync else hidden.type)
            call = F.builtin.call(
                *args,
                callee=name,
                result_type=TupleType((hidden_type, state.type, *trace_types)),
                effect=effect(
                    "read_write",
                    "gated_delta_net_state" if kind == "linear_attention" else "paged_attention_kv_cache",
                ),
                name=f"layer_{layer}_call",
                metadata={"layer_index": layer, "state_layer_index": local_layer},
            )
            hidden, updated = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{layer}")
            if kind == "linear_attention":
                if gdn_out is None:
                    gdn = updated
                else:
                    gdn_out = updated
                if trace_types:
                    traces.extend((
                        F.tensors.get_item(call, 2, name=f'gdn_trace_qkv_{local_layer}'),
                        F.tensors.get_item(call, 3, name=f'gdn_trace_input_{local_layer}'),
                    ))
            else:
                paged = updated
        if importer.mtp_kv_sync:
            self.function('main', (ids, h_input, entry_paged), (hidden, paged))
            return
        self._output_head(token_parameters, logits_indices, hidden, embedding, emb_key, mtp_prefix,
                          entry_gdn, entry_gdn_out, entry_paged, gdn, gdn_out, paged, traces,
                          h_input if importer.mtp else None)

    def _output_head(self, token_parameters, logits_indices, hidden, embedding, emb_key, mtp_prefix,
                     entry_gdn, entry_gdn_out, entry_paged, gdn, gdn_out, paged, traces, h_input):
        importer, c = self._importer, self._c
        norm_key = importer.model_prefix + 'norm.weight'
        if importer.mtp and mtp_prefix + 'shared_head_norm.weight' in importer.checkpoint.keys:
            norm_key = mtp_prefix + 'shared_head_norm.weight'
        norm = self.weight_at(norm_key, (c.hidden_size, ))
        if logits_indices is not None:
            hidden = F.tensors.gather(hidden, logits_indices, axis=0, name="select_logits_hidden",
                                      metadata={"valid_logits_indices": True})
        hidden = rms_norm(hidden, norm, c.epsilon, name='final_norm')
        lm_key = ('lm_head.weight' if 'lm_head.weight' in importer.checkpoint.keys else
                  importer.model_prefix + 'embed_tokens.weight')
        if importer.mtp and mtp_prefix + 'shared_head_head.weight' in importer.checkpoint.keys:
            lm_key = mtp_prefix + 'shared_head_head.weight'
        lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
        head = embedding if lm_key == emb_key else self.weight_at(lm_key, lm_info.shape)
        logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                              output_dtype='float32')
        token = F.nn.greedy_sample(logits, name='next_token')
        if importer.mtp:
            self.function('main', (*token_parameters, h_input, entry_paged), (logits, token, hidden, paged))
        else:
            parameters = (*token_parameters, entry_gdn, entry_paged)
            if entry_gdn_out is not None:
                parameters += (entry_gdn_out,)
            outputs = (logits, token, *((hidden,) if importer.expose_hidden else ()),
                       gdn if gdn_out is None else gdn_out, paged, *traces)
            self.function('main', parameters, outputs)

    def _build_mtp_input_state(self, importer, tokens, c, mtp_prefix, hidden):
        lanes = importer.mtp_hidden_lanes
        h_type = (tensor_type('bfloat16', (tokens, c.hidden_size)) if lanes == 1 else
                  tensor_type(VectorType(DType.BFLOAT16, (lanes,)), (tokens, c.hidden_size // lanes)))
        h_input = self.input('hidden_input', h_type, id='hidden_input')
        h_value = h_input if lanes == 1 else F.tensors.unpack(h_input, axis=-1)
        e_norm = rms_norm(hidden, self.weight_at(mtp_prefix + 'enorm.weight', (c.hidden_size,)),
                          c.epsilon, name='mtp_enorm')
        h_norm = rms_norm(h_value, self.weight_at(mtp_prefix + 'hnorm.weight', (c.hidden_size,)),
                          c.epsilon, name='mtp_hnorm')
        split_keys = tuple(mtp_prefix + 'eh_' + role + '.weight' for role in ('e', 'h'))
        if all(key in importer.checkpoint.keys for key in split_keys):
            parts = []
            for value, key in zip((e_norm, h_norm), split_keys, strict=True):
                info = importer.info(key, (c.hidden_size, c.hidden_size))
                parts.append(self.project(value, {key: self.weight_at(key, info.shape)},
                                          {key: info}, key, name='mtp_' + key.rsplit('.', 2)[1],
                                          output_dtype='float32'))
            hidden = F.tensors.cast(F.math.add(*parts), 'bfloat16', name='mtp_eh_proj')
        else:
            concat = F.tensors.concat(e_norm, h_norm, axis=-1, name='mtp_concat')
            proj_key = mtp_prefix + 'eh_proj.weight'
            proj_info = importer.info(proj_key, (c.hidden_size, 2 * c.hidden_size))
            hidden = self.project(concat, {proj_key: self.weight_at(proj_key, proj_info.shape)},
                                  {proj_key: proj_info}, proj_key, name='mtp_eh_proj')
        return hidden, h_input


def supports_sm120_ordinary_decode(metadata):
    """Compatibility helper for ordinary decode geometry checks."""
    return has_ordinary_decode_geometry(metadata, token_counts=range(1, 7), hidden_multiple=256)
