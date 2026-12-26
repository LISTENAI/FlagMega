# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical paged attention pools with legacy and ragged scheduler metadata.

Both contracts use the packed nncase KV page layout. In legacy mode the first
slot is a logical chunk position and a final update can advance its cursor.
Ragged mode binds a physical slot per token and host-owned sequence lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import IRType, RefType, TensorType, tensor_type
from flagmega.ir.schemas.states.ragged import batch_axis, paged_axes, paged_metadata
from flagmega.ir.types import DType, VectorType
from flagmega.ir.types.dim_expr import Dimension


@dataclass(frozen=True)
class PagedAttentionStateConfig:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int = 256
    num_blocks: int = 16
    lanes: int = 8
    cache_dtype: DType = DType.BFLOAT16
    kv_quant: str | None = None
    pooled_ratio: int | None = None

    max_num_seqs: int | None = None
    max_batched_tokens: int | None = None
    max_blocks_per_seq: int | None = None
    tokens: Dimension | None = None
    num_seqs: Dimension | None = None

    @property
    def is_ragged(self) -> bool:
        return self.max_num_seqs is not None

    @property
    def is_singleton_ragged(self) -> bool:
        return self.is_ragged and self.tokens.value == self.num_seqs.value == 1

    def __post_init__(self) -> None:
        values = (self.num_layers, self.num_kv_heads, self.head_dim, self.block_size, self.num_blocks, self.lanes)
        if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
            raise IRSchemaError("Paged-attention dimensions must be positive integers.")
        if self.head_dim % self.lanes:
            raise IRSchemaError(
                f"Paged-attention head dimension {self.head_dim} is not divisible by {self.lanes} lanes.")
        try:
            dtype = DType(self.cache_dtype)
        except (TypeError, ValueError) as error:
            raise IRSchemaError("Paged-attention cache element type must be bfloat16, float16, or uint8.") from error
        if self.kv_quant not in {None, "int8_g64"}:
            raise IRSchemaError(f"Unsupported paged-attention kv_quant {self.kv_quant!r}.")
        if self.pooled_ratio is not None:
            if (isinstance(self.pooled_ratio, bool) or not isinstance(self.pooled_ratio, int)
                    or self.pooled_ratio < 2 or self.block_size % self.pooled_ratio):
                raise IRSchemaError("Paged-attention pooled_ratio must be an integer >= 2 dividing block_size.")
            if self.kv_quant is not None:
                raise IRSchemaError("Paged-attention cannot combine pooled_ratio and kv_quant.")
        if self.kv_quant == "int8_g64":
            if dtype != DType.UINT8:
                raise IRSchemaError("Paged-attention int8_g64 cache requires cache_dtype=uint8.")
            if self.head_dim % 64 or self.block_size % 32:
                raise IRSchemaError("Paged-attention int8_g64 requires head_dim % 64 == 0 and block_size % 32 == 0.")
        elif dtype not in {DType.BFLOAT16, DType.FLOAT16}:
            raise IRSchemaError("Paged-attention cache element type must be bfloat16 or float16.")
        object.__setattr__(self, "cache_dtype", dtype)
        if self.is_ragged:
            pages = self.num_blocks if self.max_blocks_per_seq is None else self.max_blocks_per_seq
            if type(pages) is not int or not 1 <= pages <= self.num_blocks:
                raise IRSchemaError("Paged-attention row capacity must be within the physical page pool.")
            object.__setattr__(self, "max_blocks_per_seq", pages)
            object.__setattr__(self, "tokens", batch_axis("tokens", self.max_batched_tokens, self.tokens))
            object.__setattr__(self, "num_seqs", batch_axis("num_seqs", self.max_num_seqs, self.num_seqs))
        elif any(value is not None for value in (self.max_batched_tokens, self.max_blocks_per_seq,
                                                  self.tokens, self.num_seqs)):
            raise IRSchemaError("Ragged paged-attention configuration requires max_num_seqs.")

    @property
    def max_sequence_length(self) -> int:
        return self.block_size * (self.max_blocks_per_seq if self.is_ragged else self.num_blocks)

    @property
    def storage_planes(self) -> int:
        return 1 if self.pooled_ratio is not None else 2

    @property
    def storage_block_rows(self) -> int:
        if self.kv_quant == "int8_g64":
            return self.block_size + self.block_size // 32
        if self.pooled_ratio is not None:
            return self.block_size // self.pooled_ratio + self.pooled_ratio
        return self.block_size

    @property
    def cache_type(self):
        return tensor_type(
            VectorType(self.cache_dtype, (self.lanes,)),
            [
                self.num_blocks,
                self.num_layers,
                self.storage_planes,
                self.storage_block_rows,
                self.num_kv_heads,
                self.head_dim // self.lanes,
            ],
        )

    @property
    def storage_shape(self) -> tuple[int, ...]:
        return (
            self.num_blocks,
            self.num_layers,
            self.storage_planes,
            self.storage_block_rows,
            self.num_kv_heads,
            self.head_dim // self.lanes,
            self.lanes,
        )

    @property
    def ref_type(self) -> RefType:
        params: list[tuple[str, tuple[int, ...]]] = []
        if self.is_ragged:
            params.append(("ragged", (1,)))
        if self.kv_quant == "int8_g64":
            params.append(("kv_quant", (1,)))
        if self.pooled_ratio is not None:
            params.append(("pooled_ratio", (self.pooled_ratio,)))
        if self.is_ragged:
            return RefType("paged_attention_kv_cache", (
                ("kv_caches", self.cache_type),
                *paged_metadata(self.tokens, self.num_seqs, self.max_blocks_per_seq),
            ), tuple(params))
        return RefType(
            "paged_attention_kv_cache",
            (
                ("kv_caches", self.cache_type),
                ("query_start_loc", tensor_type(DType.INT32, [2])),
                ("seq_lens", tensor_type(DType.INT32, [1])),
                ("slot_mapping", tensor_type(DType.INT64, [1])),
                ("block_table", tensor_type(DType.INT32, [1, self.num_blocks])),
            ),
            tuple(params),
        )


def paged_attention_state_config_from_type(
    value_type: IRType,
) -> PagedAttentionStateConfig:
    """Recover the semantic cache contract encoded by a resumable RefType.

    The Python checkpoint must carry enough information to resume compilation
    without an importer-side object.  Consequently the cache configuration is
    reconstructed from the reference fields instead of hidden in compiler
    session state, matching nncase's configured reference element type.
    """

    if not isinstance(value_type, RefType) or value_type.name != "paged_attention_kv_cache":
        raise IRSchemaError(
            "Expected a configured paged-attention cache reference."
        )
    from flagmega.ir.schemas.states.speculative_verify import INDEX_TRACE_LAYOUT, split_verify_trace

    value_type, _ = split_verify_trace(value_type, INDEX_TRACE_LAYOUT)
    fields = dict(value_type.fields)
    cache = fields.get("kv_caches")
    if not isinstance(cache, TensorType) or not isinstance(cache.dtype, VectorType):
        raise IRSchemaError(
            "Expected a configured paged-attention cache reference with a "
            "vectorized kv_caches field."
        )
    params = dict(value_type.parameters)
    kv_quant = "int8_g64" if params.get("kv_quant") == (1,) else None
    pooled_param = params.get("pooled_ratio")
    pooled_ratio = int(pooled_param[0]) if pooled_param and len(pooled_param) == 1 else None
    allowed_dtypes = {DType.UINT8} if kv_quant == "int8_g64" else {DType.BFLOAT16, DType.FLOAT16}
    if cache.dtype.elem_type not in allowed_dtypes:
        raise IRSchemaError("Paged-attention KV cache element type does not match its cache quantization contract.")
    if len(cache.dtype.lanes) != 1:
        raise IRSchemaError(
            "Paged-attention state currently requires one cache vector axis."
        )
    if cache.rank != 6 or any(not dimension.is_fixed for dimension in cache.shape):
        raise IRSchemaError(
            "Paged-attention KV cache must have a static rank-six physical type."
        )
    shape = tuple(dimension.fixed_value for dimension in cache.shape)
    expected_planes = 1 if pooled_ratio is not None else 2
    if shape[2] != expected_planes:
        raise IRSchemaError("Paged-attention KV cache axis 2 does not match its storage planes.")
    lanes = prod(cache.dtype.lanes)
    if kv_quant == "int8_g64":
        if shape[3] % 33:
            raise IRSchemaError("Paged-attention int8_g64 storage rows must be divisible by 33.")
        block_size = shape[3] * 32 // 33
    elif pooled_ratio is not None:
        block_size = (shape[3] - pooled_ratio) * pooled_ratio
    else:
        block_size = shape[3]
    config = PagedAttentionStateConfig(
        num_layers=shape[1],
        num_kv_heads=shape[4],
        head_dim=shape[5] * lanes,
        block_size=block_size,
        num_blocks=shape[0],
        lanes=lanes,
        cache_dtype=cache.dtype.elem_type,
        kv_quant=kv_quant,
        pooled_ratio=pooled_ratio,
        **(paged_axes(fields) if is_ragged_paged_type(value_type) else {}),
    )
    expected_fields = dict(config.ref_type.fields)
    if fields != expected_fields or value_type.parameters != config.ref_type.parameters:
        raise IRSchemaError(
            "Paged-attention cache reference fields do not match its encoded configuration."
        )
    return config


def is_ragged_paged_type(value_type) -> bool:
    return (isinstance(value_type, RefType) and value_type.name == "paged_attention_kv_cache"
            and dict(value_type.parameters).get("ragged") == (1,))
