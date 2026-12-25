# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Architecture-dispatched model import entry point used by the CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import Checkpoint, checkpoint_from_path
from flagmega.importer.core.ragged import RaggedBatch
from flagmega.importer.core.registry import ModelImporterRegistry, ModelImporterSpec
from flagmega.importer.models.glm5_moe import Glm5MoeImporter, Glm5MoeModelImporter
from flagmega.importer.models.llama3.importer import Llama3LayerImporter, Llama3ModelImporter
from flagmega.importer.models.qwen3.importer import Qwen3LayerImporter, Qwen3ModelImporter
from flagmega.importer.models.qwen3_5.common import Qwen35Layer0Importer
from flagmega.importer.models.qwen3_5.dense import Qwen35DenseImporter
from flagmega.importer.models.qwen3_5.moe import Qwen35MoeImporter
from flagmega.importer.models.qwen4_moe import Qwen4MoeImporter
from flagmega.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3, VLLM_INDUCTOR_LEVEL3
from flagmega.importer.numerics.llama3 import apply_llama3_vllm_profile
from flagmega.importer.numerics.qwen3 import apply_qwen3_vllm_profile
from flagmega.importer.numerics.qwen3_5_moe import apply_qwen35_moe_vllm_profile
from flagmega.ir import DType, IRModule, verify_module
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2, parse_shape_bucket

importer_registry = ModelImporterRegistry()


def _is_in_place_gguf(source: Checkpoint) -> bool:
    return bool(getattr(source, "references_sources", False)) and isinstance(source.config.get("gguf"), Mapping)


def _import_ggml_decoder_layer(source: Checkpoint, layer: int, revision: str | None) -> IRModule:
    from flagmega.importer.ggml_decoder import GgmlDecoderImporter

    return GgmlDecoderImporter(source, layers=(layer,), revision=revision or "ggml-gguf").import_module()


def _import_ggml_decoder_model(source: Checkpoint, revision: str | None) -> IRModule:
    from flagmega.importer.ggml_decoder import GgmlDecoderImporter

    return GgmlDecoderImporter(source, revision=revision or "ggml-gguf").import_module()


def _import_qwen4_exp_layer(source: Checkpoint, layer: int, revision: str | None) -> IRModule:
    from flagmega.importer.qwen4_exp import Qwen4ExpImporter

    return Qwen4ExpImporter(source, layers=(layer,), revision=revision or "qwen4exp-gguf").import_module()


def _import_qwen4_exp_model(source: Checkpoint, revision: str | None) -> IRModule:
    from flagmega.importer.qwen4_exp import Qwen4ExpImporter

    return Qwen4ExpImporter(source, revision=revision or "qwen4exp-gguf").import_module()


def register_builtin_importers(registry: ModelImporterRegistry) -> None:
    registry.register(ModelImporterSpec(
        "llama3", frozenset({"LlamaForCausalLM"}), frozenset({"llama"}),
        lambda source, layer, revision, **options: Llama3LayerImporter(
            source, layer=layer, revision=revision, **options).import_module(),
        lambda source, revision, **options: Llama3ModelImporter(
            source, revision=revision, **options).import_module(),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_llama3_vllm_profile},
    ))
    from flagmega.importer.models.qwen_image_21 import DIT, TEXT, VAE, import_dit, import_text, import_vae, reject_layer

    for kind, architecture, callback in (
        (TEXT, "Qwen3VLForConditionalGeneration", import_text),
        (DIT, "QwenImage21Transformer2DModel", import_dit),
        (VAE, "AutoencoderKLQwenImage21", import_vae),
    ):
        registry.register(ModelImporterSpec(
            kind, frozenset({architecture}), frozenset({kind}), reject_layer, callback,
        ))

    from flagmega.importer.models.qwen3_5.dflash import DFlashImporter
    registry.register(ModelImporterSpec(
        "dflash", frozenset({"DFlashForCausalLM"}), frozenset({"dflash"}),
        lambda source, layer, revision, **options: DFlashImporter(source).import_module(),
        lambda source, revision, **options: DFlashImporter(source).import_module(),
    ))
    registry.register(ModelImporterSpec(
        "qwen3",
        frozenset({"Qwen3ForCausalLM"}),
        frozenset({"qwen3"}),
        lambda source, layer, revision, **options: (
            _import_ggml_decoder_layer(source, layer, revision)
            if _is_in_place_gguf(source)
            else Qwen3LayerImporter(source, layer=layer, revision=revision, **options).import_module()
        ),
        lambda source, revision, **options: (
            _import_ggml_decoder_model(source, revision)
            if _is_in_place_gguf(source)
            else Qwen3ModelImporter(source, revision=revision, **options).import_module()
        ),
        numerical_profiles={VLLM_INDUCTOR_LEVEL3: apply_qwen3_vllm_profile},
    ))
    registry.register(
        ModelImporterSpec(
            "qwen3.5",
            frozenset({"Qwen3_5ForConditionalGeneration"}),
            frozenset({"qwen3_5"}),
            lambda source, layer, revision, **options: (
                _import_ggml_decoder_layer(source, layer, revision)
                if _is_in_place_gguf(source)
                else _import_qwen35_layer(source, layer, revision, **options)
            ),
            lambda source, revision, **options: (
                _import_ggml_decoder_model(source, revision)
                if _is_in_place_gguf(source)
                else Qwen35DenseImporter(source, revision=revision, **options).import_module()
            ),
        ))
    registry.register(ModelImporterSpec(
        "glm5_moe",
        frozenset({"Glm5NextForConditionalGeneration"}),
        frozenset({"glm5_next_text"}),
        lambda source, layer, revision, **options: Glm5MoeImporter(
            source, layer=layer, revision=revision).import_module(),
        lambda source, revision, **options: Glm5MoeModelImporter(source, revision=revision).import_module(),
    ))
    registry.register(
        ModelImporterSpec(
            "qwen3.5_moe",
            frozenset({"Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"}),
            frozenset({"qwen3_5_moe", "qwen3_5_moe_text"}),
            lambda source, layer, revision, *, batch, **options: _import_qwen35_moe(
                source, layer, revision, batch=batch, **options),
            lambda source, revision, *, batch, **options: _import_qwen35_moe(
                source, None, revision, batch=batch, **options),
            numerical_profiles={VLLM_AE10_INDUCTOR_LEVEL3: apply_qwen35_moe_vllm_profile},
        ))
    registry.register(ModelImporterSpec(
        "minicpm5_moe",
        frozenset({"MiniCPM5MoEForCausalLM"}),
        frozenset({"minicpm5_moe"}),
        lambda source, layer, revision, **options: _import_ggml_decoder_layer(source, layer, revision),
        lambda source, revision, **options: _import_ggml_decoder_model(source, revision),
    ))
    registry.register(ModelImporterSpec(
        "qwen4_moe",
        frozenset({"Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM",
                   "Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"}),
        frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4exp"}),
        lambda source, layer, revision, **options: (
            _import_qwen4_exp_layer(source, layer, revision)
            if _is_in_place_gguf(source)
            else Qwen4MoeImporter(
                source, layer=layer, revision=revision,
                context_tokens=options.get("context_tokens"),
                num_tokens=options.get("num_tokens", 1),
                qsa_query_block=options.get("qsa_query_block", 1),
            ).import_module()
        ),
        lambda source, revision, **options: (
            _import_qwen4_exp_model(source, revision)
            if _is_in_place_gguf(source)
            else Qwen4MoeImporter(
                source, revision=revision, buckets=options.get("buckets"),
                context_tokens=options.get("context_tokens"),
                num_tokens=options.get("num_tokens", 1),
                qsa_query_block=options.get("qsa_query_block", 1),
                cuda_graph_decode=options.get("cuda_graph_decode", True),
            ).import_module()
        ),
    ))

    registry.register(
        ModelImporterSpec(
            "qwen4",
            frozenset({"Qwen4ForConditionalGeneration"}),
            frozenset({"qwen4"}),
            lambda source, layer, revision, *, batch, **options: _import_qwen4(
                source, layer, revision, **options),
            lambda source, revision, *, batch, **options: _import_qwen4(
                source, None, revision, **options),
        ))


def _import_qwen35_layer(source: Checkpoint, layer: int, revision: str | None, *, batch: RaggedBatch) -> IRModule:
    if layer != 0:
        raise ImporterError("Qwen3.5/Qwen3.8 single-layer import currently supports only layer 0.")
    return Qwen35Layer0Importer(source, revision=revision, batch=batch).import_module()


def _import_qwen35_moe(source: Checkpoint, layer: int | None, revision: str | None, *,
                       batch: RaggedBatch, **options) -> IRModule:
    if _is_in_place_gguf(source):
        return (_import_ggml_decoder_model(source, revision) if layer is None
                else _import_ggml_decoder_layer(source, layer, revision))
    if source.config.get("quantization_config", {}).get("quant_method") == "gguf":
        from flagmega.importer.models.qwen3_5.gguf import Qwen35MoeGgufImporter

        if options.get("execution_phase", "decode") != "decode":
            raise ImporterError("GGUF Qwen3.5 MoE decode currently supports only the decode-1 execution phase.")
        return Qwen35MoeGgufImporter(source, layer=layer, revision=revision, **options).import_module()
    return Qwen35MoeImporter(source, layer=layer, revision=revision, batch=batch, **options).import_module()


def _import_qwen4(source: Checkpoint, layer: int | None, revision: str | None, **options) -> IRModule:
    if layer is not None:
        raise ImporterError("Qwen4 imports the full model only; HC/PLE depend on the complete stream.")
    if source.config.get("quantization_config", {}).get("quant_method") != "gguf":
        raise ImporterError("Qwen4 currently requires a native GGUF checkpoint.")
    from flagmega.importer.models.qwen4.gguf import Qwen4GgufImporter

    return Qwen4GgufImporter(source, layer=None, revision=revision, **options).import_module()


register_builtin_importers(importer_registry)


def import_model_layer(
    checkpoint: Checkpoint | str,
    *,
    layer: int = 0,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    max_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    shape_bucket: Mapping[str, object] | None = None,
    buckets: Sequence[tuple[str, int, int]] | None = None,
    enable_shape_bucket: bool = True,
    entry: str | None = None,
    context_tokens: int | None = None,
    num_tokens: int = 1,
    qsa_query_block: int = 1,
    in_place_gguf: bool = False,
    qwen3_compute_dtype: DType | str | None = None,
) -> IRModule:
    """Import one layer after resolving the architecture from the checkpoint."""
    return _import(checkpoint, layer, revision, numerical_profile, max_batched_tokens, max_num_seqs,
                   shape_bucket, buckets, enable_shape_bucket, entry, True, in_place_gguf,
                   context_tokens=context_tokens, num_tokens=num_tokens, qsa_query_block=qsa_query_block,
                   qwen3_compute_dtype=qwen3_compute_dtype)


def import_model(
    checkpoint: Checkpoint | str,
    *,
    revision: str | None = None,
    numerical_profile: str = "nncase",
    max_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    shape_bucket: Mapping[str, object] | None = None,
    buckets: Sequence[tuple[str, int, int]] | None = None,
    enable_shape_bucket: bool = True,
    entry: str | None = None,
    context_tokens: int | None = None,
    num_tokens: int = 1,
    qsa_query_block: int = 1,
    cuda_graph_decode: bool = True,
    in_place_gguf: bool = False,
    qwen3_compute_dtype: DType | str | None = None,
) -> IRModule:
    """Import a complete supported model after architecture dispatch."""
    return _import(checkpoint, None, revision, numerical_profile, max_batched_tokens, max_num_seqs,
                   shape_bucket, buckets, enable_shape_bucket, entry, cuda_graph_decode, in_place_gguf,
                   context_tokens=context_tokens, num_tokens=num_tokens, qsa_query_block=qsa_query_block,
                   qwen3_compute_dtype=qwen3_compute_dtype)


def _import(
    checkpoint, layer, revision, profile, token_limit, seq_limit, shape_bucket, buckets, enable, entry,
    cuda_graph_decode=True, in_place_gguf=False, *, context_tokens=None, num_tokens=1, qsa_query_block=1,
    qwen3_compute_dtype=None,
):
    source = (
        checkpoint_from_path(checkpoint, in_place_gguf=in_place_gguf)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    spec = importer_registry.resolve(source.config, full_model=layer is None)
    transform = spec.numerical_transform(profile)
    if shape_bucket is not None and buckets is not None:
        raise ImporterError("Specify either shape_bucket or buckets.")
    if shape_bucket is not None:
        shape_bucket = parse_shape_bucket(shape_bucket)
        if shape_bucket["schema"] != DECLARATION_SCHEMA_V2:
            raise ImporterError("New imports require a ShapeBucket/v2 declaration.")
    variables = {} if shape_bucket is None else shape_bucket.get("variables", {})
    if token_limit is None:
        token_limit = (max(high for _, _, high in buckets) if buckets else
                       variables.get("tokens", variables.get("prefix_tokens", {})).get("max"))
    if seq_limit is None:
        seq_limit = variables.get("num_seqs", {}).get("max")
    batch = RaggedBatch(RaggedBatch.max_batched_tokens if token_limit is None else token_limit,
                       RaggedBatch.max_num_seqs if seq_limit is None else seq_limit)
    if spec.name != "qwen4_moe" and (context_tokens is not None or num_tokens != 1 or qsa_query_block != 1):
        raise ImporterError(f"Importer {spec.name!r} does not accept context_tokens, num_tokens, or qsa_query_block.")
    extra = ({"context_tokens": context_tokens, "num_tokens": num_tokens, "qsa_query_block": qsa_query_block}
             if spec.name == "qwen4_moe" else {})
    qwen3_extra = (
        {"compute_dtype": qwen3_compute_dtype}
        if spec.name == "qwen3" and qwen3_compute_dtype is not None else {}
    )
    if layer is None:
        assert spec.import_model is not None
        options = (
            {"buckets": buckets, "cuda_graph_decode": cuda_graph_decode, **extra}
            if spec.name == "qwen4_moe" else qwen3_extra
        )
        module = spec.import_model(source, revision, batch=batch, **options)
    else:
        module = spec.import_layer(source, layer, revision, batch=batch, **extra, **qwen3_extra)
    module = select_entry(module, entry)
    declaration = module.metadata.get("shape_bucket")
    if declaration is None and (token_limit is not None or seq_limit is not None or shape_bucket is not None):
        raise ImporterError(f"Importer {spec.name!r} does not expose a dynamic batch contract.")
    if buckets is not None and spec.name != "qwen4_moe":
        axes = declaration["variables"]
        declaration = batch.declaration(
            logits="logits_rows" in axes, sequences="num_seqs" in axes,
            token_axis="prefix_tokens" if "prefix_tokens" in axes else "tokens", ranges=buckets,
        )
    if shape_bucket is not None:
        declaration = shape_bucket
    if declaration is not None:
        if not enable:
            declaration = {**declaration, "enable": False}
        module = replace(module, metadata={**module.metadata, "shape_bucket": declaration})
    return verify_module(transform(module))


def select_entry(module: IRModule, entry: str | None) -> IRModule:
    if entry is None or entry == module.entry:
        return module
    function = module.function_map.get(entry)
    if function is None or function.attrs.get("calling_convention") == "device":
        raise ImporterError(f"Unknown model entry {entry!r}.")
    if module.stage not in {"imported", "canonical"}:
        raise ImporterError("Selecting a new entry requires an imported or canonical checkpoint.")
    return replace(module, entry=entry)


def apply_numerical_profile(module: IRModule, profile: str) -> IRModule:
    """Apply a source-runtime contract to trusted imported Python IR.

    Reapplying the same contract is idempotent. Never silently reinterpret a
    checkpoint from another profile or mutate a lowered/distributed ABI.
    """
    if module.stage != "imported":
        raise ImporterError("Numerical profiles require imported IR; later checkpoints already encode their contract.")
    existing = module.metadata.get("numerical_contract", "nncase")
    if existing not in {"default", "nncase"} and existing != profile:
        raise ImporterError(f"Cannot change numerical contract {existing!r} to {profile!r}; re-import the model.")
    spec = importer_registry.resolve(module.metadata, full_model=False)
    transform = spec.numerical_transform(profile)
    return verify_module(transform(module))


__all__ = [
    "apply_numerical_profile",
    "import_model",
    "import_model_layer",
    "importer_registry",
    "register_builtin_importers",
]
