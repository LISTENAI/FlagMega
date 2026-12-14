// FlagMega high_level stage=unused_functions_removed semantic_hash=60ee83cea93e4d515f9526f919ba19b33147201f5d690a7de26f6aba5a24d9c9
%decode_attention_0 = fn(%decode_attention_0_hidden: bf16<8>[6,640], %decode_attention_0_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_attention_0_layer_id: i32[], %decode_attention_0_advance_sequence: bool[], %decode_attention_0_rotary_cos: f32<2,8>[6,1,4], %decode_attention_0_rotary_sin: f32<2,8>[6,1,4], %decode_attention_0_key_bias: f32[], %decode_attention_0_input_layernorm_weight: f32[5120], %decode_attention_0_self_attn_k_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_v_proj_weight: U8[1024,2720], %decode_attention_0_self_attn_k_norm_weight: f32[256]): // (bf16<8>[6,640], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, i32[], bool[], f32<2,8>[6,1,4], f32<2,8>[6,1,4], f32[], f32[5120], U8[1024,2720], U8[1024,2720], f32[256]) -> (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Tensors.Pack(Axes: [0], Lanes: [8], const(f32[5120] : splat(0.0))): // f32<8>[640] name='mtp_enorm.vectorized.pack3'
    %w1 = Math.VectorizedBinary(BinaryOp: 'add', LhsPack: {axes: [0], lanes: [4]}, RhsPack: {axes: [0], lanes: [4]}, %decode_attention_0_input_layernorm_weight, const(f32[5120] : splat(1.0))): // f32<4>[1280] name='n17.vectorized.compute'
    %w2 = Tensors.Bitcast(Dtype: {elem_type: 'float32', kind: 'vector', lanes: [8]}, %w1): // f32<8>[640] name='decode_attention_0_input_norm.vectorized.pack2'
    %w3 = Math.VectorizedBinary(BinaryOp: 'add', LhsPack: {axes: [0], lanes: [4]}, RhsPack: {axes: [0], lanes: [4]}, %decode_attention_0_self_attn_k_norm_weight, const(f32[256] : splat(1.0))): // f32<4>[64] name='n27.vectorized.compute'
    %w4 = Tensors.Bitcast(Dtype: 'float32', %w3): // f32[256] name='n27'
    %w5 = Tensors.BroadcastTo(Shape: [1], %decode_attention_0_key_bias): // f32[1] name='n13'
  }
  // compute
  %0  = NN.NormStats(Axis: -1, UseMean: False, %decode_attention_0_hidden): // f32[1,6,1] name='n18'
  %1  = NN.NormApply(Axis: -1, Epsilon: 9.999999974752427e-07, OutputDtype: 'bfloat16', RoundBeforeScale: False, UseMean: False, %decode_attention_0_hidden, %0, %w2, %w0): // bf16<8>[6,640] name='decode_attention_0_input_norm.vectorized.compute'
  %2  = Tensors.Bitcast(Dtype: 'bfloat16', %1): // bf16[6,5120] name='decode_attention_0_input_norm'
  %3  = Math.Q8_1Prepare(GraphSchema: 'flagmega.iq4-q8-graph/r003-v2', GroupCount: 160, GroupSize: 32, LogicalK: 5120, NativeInterface: 'K4L32-Q8_1-DP4A/r003-v2', NumericalProfile: 'H003-N-v2', NumericalProfileHash: '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1', PaddedK: 5120, PlanHash: 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4', Q8Abi: 'Q8_1-bytes36-le/v1', RecordBytes: 36, SourceDtype: 'bfloat16', SourceVersionKey: 'decode_attention_0_input_norm:current-call-step/rewrite-every-replay:decode_attention_0_k', %2): // U8[6,160,36] !read_write<q8-activation:decode_attention_0_input_norm:current-call-step/rewrite-every-replay:decode_attention_0_k> name='decode_attention_0_k.q8_prepare'
  %4  = Math.IQ4XSQ8_1MatMul(GraphSchema: 'flagmega.iq4-q8-graph/r003-v2', GroupCount: 160, GroupSize: 32, LogicalK: 5120, LogicalN: 1024, NativeInterface: 'K4L32-Q8_1-DP4A/r003-v2', NumericalProfile: 'H003-N-v2', NumericalProfileHash: '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1', OutputDataType: 'bfloat16', OutputLanes: [8], PaddedK: 5120, PlanHash: 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4', Q8Abi: 'Q8_1-bytes36-le/v1', RecordBytes: 36, SourceDtype: 'bfloat16', SourceVersionKey: 'decode_attention_0_input_norm:current-call-step/rewrite-every-replay:decode_attention_0_k', WeightBlockK: 128, WeightBlockN: 128, WeightEncoding: 'IQ4_XS', %3, %decode_attention_0_self_attn_k_proj_weight, const(f32[8,40] : splat(1.0))): // bf16<8>[6,128] name='decode_attention_0_k.packed'
  %5  = Tensors.Reshape(Shape: [6, 4, 32], %4): // bf16<8>[6,4,32] name='n28.vectorized.pack0'
  %6  = Tensors.Bitcast(Dtype: 'bfloat16', %5): // bf16[6,4,256] name='n21'
  %7  = NN.NormStats(Axis: -1, UseMean: False, %5): // f32[1,6,4,1] name='n28'
  %8  = NN.NormApply(Axis: -1, Epsilon: 9.999999974752427e-07, OutputDtype: 'bfloat16', RoundBeforeScale: False, UseMean: False, %6, %7, %w4, %w5): // bf16[6,4,256] name='decode_attention_0_k_norm'
  %9  = Tensors.Pack(Axes: [2], Lanes: [8], %8): // bf16<8>[6,4,32] name='n29.propagated.input_pack'
  %10 = FTT.VectorizedRoPE(RotaryDim: 64, %9, %decode_attention_0_rotary_cos, %decode_attention_0_rotary_sin): // bf16<8>[6,4,32] name='n29'
  %11 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %10, %decode_attention_0_state, %decode_attention_0_layer_id, const(bool[] : False)): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n32'
  %12 = Math.IQ4XSQ8_1MatMul(GraphSchema: 'flagmega.iq4-q8-graph/r003-v2', GroupCount: 160, GroupSize: 32, LogicalK: 5120, LogicalN: 1024, NativeInterface: 'K4L32-Q8_1-DP4A/r003-v2', NumericalProfile: 'H003-N-v2', NumericalProfileHash: '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1', OutputDataType: 'bfloat16', OutputLanes: [8], PaddedK: 5120, PlanHash: 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4', Q8Abi: 'Q8_1-bytes36-le/v1', RecordBytes: 36, SourceDtype: 'bfloat16', SourceVersionKey: 'decode_attention_0_input_norm:current-call-step/rewrite-every-replay:decode_attention_0_k', WeightBlockK: 128, WeightBlockN: 128, WeightEncoding: 'IQ4_XS', %3, %decode_attention_0_self_attn_v_proj_weight, const(f32[8,40] : splat(1.0))): // bf16<8>[6,128] name='decode_attention_0_v.packed'
  %13 = Tensors.Reshape(Shape: [6, 4, 32], %12): // bf16<8>[6,4,32] name='n30'
  %14 = NN.UpdatePagedAttentionKVCache(CacheKind: 'value', Layout: ['seq', 'head', 'dim'], %13, %11, %decode_attention_0_layer_id, %decode_attention_0_advance_sequence): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n33'
  %15 = Tensors.Bitcast(Dtype: 'float32', %decode_attention_0_rotary_cos): // f32[6,1,64] name='decode_attention_0_rotary_cos.boundary_restore'
  %16 = Tensors.Bitcast(Dtype: 'float32', %decode_attention_0_rotary_sin): // f32[6,1,64] name='decode_attention_0_rotary_sin.boundary_restore'
  %17 = NN.RoPE(RotaryDim: 64, %8, %15, %16): // bf16[6,4,256] name='decode_attention_0_k_rope'
  return (%17, %14)
}
%main = fn(%input_ids: i32[6], %hidden_input: bf16[6,5120], %paged_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}): // (i32[6], bf16[6,5120], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) -> (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Math.VectorizedBinary(BinaryOp: 'add', LhsPack: {axes: [0], lanes: [4]}, RhsPack: {axes: [0], lanes: [4]}, WeightRef(f32[5120], 'model.language_model.layers.64.nextn.enorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32<4>[1280] name='n3.vectorized.compute'
    %w1 = Tensors.Bitcast(Dtype: {elem_type: 'float32', kind: 'vector', lanes: [8]}, %w0): // f32<8>[640] name='mtp_enorm.vectorized.pack2'
    %w2 = Tensors.Pack(Axes: [0], Lanes: [8], const(f32[5120] : splat(0.0))): // f32<8>[640] name='mtp_enorm.vectorized.pack3'
    %w3 = Math.VectorizedBinary(BinaryOp: 'add', LhsPack: {axes: [0], lanes: [4]}, RhsPack: {axes: [0], lanes: [4]}, WeightRef(f32[5120], 'model.language_model.layers.64.nextn.hnorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[5120] : splat(1.0))): // f32<4>[1280] name='n9.vectorized.compute'
    %w4 = Tensors.Bitcast(Dtype: {elem_type: 'float32', kind: 'vector', lanes: [8]}, %w3): // f32<8>[640] name='mtp_hnorm.vectorized.pack2'
  }
  // compute
  %0  = NN.Embedding(OutputLanes: [8], PaddingIdx: 248055, WeightEncoding: 'IQ4_XS', %input_ids, WeightRef(U8[248320,2720], 'model.language_model.embed_tokens.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // bf16<8>[6,640] name='token_embedding.packed'
  %1  = NN.NormStats(Axis: -1, UseMean: False, %0): // f32[1,6,1] name='n4'
  %2  = NN.NormApply(Axis: -1, Epsilon: 9.999999974752427e-07, OutputDtype: 'bfloat16', RoundBeforeScale: False, UseMean: False, %0, %1, %w1, %w2): // bf16<8>[6,640] name='mtp_enorm.vectorized.compute'
  %3  = Tensors.Pack(Axes: [1], Lanes: [8], %hidden_input): // bf16<8>[6,640] name='n10.vectorized.pack0'
  %4  = NN.NormStats(Axis: -1, UseMean: False, %3): // f32[1,6,1] name='n10'
  %5  = NN.NormApply(Axis: -1, Epsilon: 9.999999974752427e-07, OutputDtype: 'bfloat16', RoundBeforeScale: False, UseMean: False, %3, %4, %w4, %w2): // bf16<8>[6,640] name='mtp_hnorm.vectorized.compute'
  %6  = Tensors.Concat(Axis: -1, %2, %5): // bf16<8>[6,1280] name='mtp_concat.propagated.concat'
  %7  = Tensors.Bitcast(Dtype: 'bfloat16', %6): // bf16[6,10240] name='mtp_concat'
  %8  = Math.Q8_1Prepare(GraphSchema: 'flagmega.iq4-q8-graph/r003-v2', GroupCount: 320, GroupSize: 32, LogicalK: 10240, NativeInterface: 'K4L32-Q8_1-DP4A/r003-v2', NumericalProfile: 'H003-N-v2', NumericalProfileHash: '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1', PaddedK: 10240, PlanHash: 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4', Q8Abi: 'Q8_1-bytes36-le/v1', RecordBytes: 36, SourceDtype: 'bfloat16', SourceVersionKey: 'mtp_concat:current-call-step/rewrite-every-replay:mtp_eh_proj', %7): // U8[6,320,36] !read_write<q8-activation:mtp_concat:current-call-step/rewrite-every-replay:mtp_eh_proj> name='mtp_eh_proj.q8_prepare'
  %9  = Math.IQ4XSQ8_1MatMul(GraphSchema: 'flagmega.iq4-q8-graph/r003-v2', GroupCount: 320, GroupSize: 32, LogicalK: 10240, LogicalN: 5120, NativeInterface: 'K4L32-Q8_1-DP4A/r003-v2', NumericalProfile: 'H003-N-v2', NumericalProfileHash: '2d0483edc3787d3dab325f3665e205bec952216a146937152300d3fc4a26ccb1', OutputDataType: 'bfloat16', OutputLanes: [8], PaddedK: 10240, PlanHash: 'eaa88d099e7d4c9cb33b24793abbaa6e1b42159900c032c40b958ffd1d8bebc4', Q8Abi: 'Q8_1-bytes36-le/v1', RecordBytes: 36, SourceDtype: 'bfloat16', SourceVersionKey: 'mtp_concat:current-call-step/rewrite-every-replay:mtp_eh_proj', WeightBlockK: 128, WeightBlockN: 128, WeightEncoding: 'IQ4_XS', %8, WeightRef(U8[5120,5440], 'model.language_model.layers.64.nextn.eh_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), const(f32[40,80] : splat(1.0))): // bf16<8>[6,640] name='mtp_eh_proj.packed'
  %10 = NN.RotaryEmbedding(AttentionScaling: 1.0, HeadDim: 64, OutputLanes: [2, 8], Theta: 10000000.0, %9, %paged_state): // (f32<2,8>[6,1,4], f32<2,8>[6,1,4]) !read<paged_attention_kv_cache> name='position_embeddings.packed'
  %11 = GetItem(%10, 0): // f32<2,8>[6,1,4] name='position_embeddings.packed.0'
  %12 = GetItem(%10, 1): // f32<2,8>[6,1,4] name='position_embeddings.packed.1'
  %13 = Call(Callee: 'decode_attention_0', %9, %paged_state, const(i32[] : 0), const(bool[] : True), %11, %12, const(f32[] : 0.0), WeightRef(f32[5120], 'model.language_model.layers.64.input_layernorm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.k_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(U8[1024,2720], 'model.language_model.layers.64.self_attn.v_proj.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf'), WeightRef(f32[256], 'model.language_model.layers.64.self_attn.k_norm.weight', Source: 'qwen3.8-27b-IQ4_XS-pure.gguf')): // (bf16[6,4,256], &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_64_call'
  %14 = GetItem(%13, 0): // bf16[6,4,256] name='layer_64_0'
  %15 = GetItem(%13, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,1,2,256,4,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_64_1'
  return (%14, %15)
}

// selections
select vectorization.n4 = vectorization.norm_stats.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.mtp_enorm = vectorization.norm_apply.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.n10 = vectorization.norm_stats.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.mtp_hnorm = vectorization.norm_apply.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.n18 = vectorization.norm_stats.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.decode_attention_0_input_norm = vectorization.norm_apply.reduction_axis // kind=vectorization, origin=default-policy
select vectorization.n27 = vectorization.last_axis // kind=vectorization, origin=default-policy
select vectorization.n28 = vectorization.norm_stats.reduction_axis // kind=vectorization, origin=default-policy
