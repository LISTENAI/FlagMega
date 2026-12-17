// FlagMega high_level stage=distribution_candidates semantic_hash=fe3b282a7711c14ca467a415ca74cb0a8e603797a16dc32fd55a3bad72fb6d7c
%decode_linear = fn(%decode_linear_streams: f32[1,8192], %decode_linear_state: &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}, %decode_linear_layer_id: i32[], %decode_linear_linear_attn_conv1d_weight: bf16[8192,1,4], %decode_linear_linear_attn_A_log: bf16[32], %decode_linear_linear_attn_dt_bias: bf16[32], %decode_linear_linear_attn_norm_weight: bf16[128], %decode_linear_linear_attn_out_proj_weight_q6_k: U8[2048,3360], %decode_linear_attn_hyper_connection_hc_norm_weight: bf16[8192], %decode_linear_attn_hyper_connection_input_mix_weight_up_weight_codes: U8[8192,256], %decode_linear_attn_hyper_connection_input_mix_weight_up_weight_scales: f16[8192,8], %decode_linear_mlp_hyper_connection_hc_norm_weight: bf16[8192], %decode_linear_mlp_hyper_connection_input_mix_weight_up_weight_codes: U8[8192,256], %decode_linear_mlp_hyper_connection_input_mix_weight_up_weight_scales: f16[8192,8], %decode_linear_linear_attn_in_proj_qkvz_weight_q6_k: U8[12288,1680], %decode_linear_linear_attn_in_proj_ba_weight: bf16[64,2048], %decode_linear_attn_hyper_connection_input_mix_weight_down_inject_weight_codes: U8[260,8192], %decode_linear_attn_hyper_connection_input_mix_weight_down_inject_weight_scales: f16[260,256], %decode_linear_mlp_hyper_connection_input_mix_weight_down_inject_weight_codes: U8[260,8192], %decode_linear_mlp_hyper_connection_input_mix_weight_down_inject_weight_scales: f16[260,256]): // (f32[1,8192], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}, i32[], bf16[8192,1,4], bf16[32], bf16[32], bf16[128], U8[2048,3360], bf16[8192], U8[8192,256], f16[8192,8], bf16[8192], U8[8192,256], f16[8192,8], U8[12288,1680], bf16[64,2048], U8[260,8192], f16[260,256], U8[260,8192], f16[260,256]) -> (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]})
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0000 // fingerprint=f84afaa32e83811d0fc5ce60315528d286b2f078c363dd293dcda887f76c0128
    {
      yield (const(f32[12288,8] : splat(1.0)))
    }
    constant_recipe constant_recipe_0684 // fingerprint=309e50555ec72e52206f3d86777287a3bb5dae71e0ad05d0e4bc475ef59ca53a
    {
      yield (const(f32[2048,16] : splat(1.0)))
    }
    %w0 = None(): // none name='n12.none'
    %w1 = Tensors.Cast(Dtype: 'float32', %decode_linear_linear_attn_conv1d_weight): // f32[8192,1,4] name='n33'
    %w2 = Tensors.Cast(Dtype: 'float32', %decode_linear_linear_attn_A_log): // f32[32] name='n36'
    %w3 = Tensors.Cast(Dtype: 'float32', %decode_linear_linear_attn_dt_bias): // f32[32] name='n37'
    %w4 = Tensors.Cast(Dtype: 'float32', %decode_linear_linear_attn_norm_weight): // f32[128] name='n38'
  }
  // compute
  %0  = NN.HcPreNorm(Epsilon: 1e-06, HcCount: 4, OutputDtype: 'float32', WeightBias: 1.0, %decode_linear_streams, %w0, %decode_linear_attn_hyper_connection_hc_norm_weight): // f32[1,8192] name='n12'
  %1  = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %0, %decode_linear_attn_hyper_connection_input_mix_weight_down_inject_weight_codes, %decode_linear_attn_hyper_connection_input_mix_weight_down_inject_weight_scales): // f32[1,260] name='decode_linear_attn_hc_down'
  %2  = NN.HcPreDownGate(DownScale: 0.25, InjectInScale: 0.25, InjectOutScale: 2.0, UpRank: 256, %1): // (f32[1,256], f32[1,4]) name='n17.gate'
  %3  = GetItem(%2, 0): // f32[1,256] name='n17'
  %4  = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %3, %decode_linear_attn_hyper_connection_input_mix_weight_up_weight_codes, %decode_linear_attn_hyper_connection_input_mix_weight_up_weight_scales): // f32[1,8192] name='decode_linear_attn_hc_up'
  %5  = NN.HcPreCollapse(HcCount: 4, StreamScale: 0.25, %0, %4): // f32[1,2048] name='n24'
  %6  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %5, %decode_linear_linear_attn_in_proj_qkvz_weight_q6_k, ConstAssetRef(f32[12288,8], Recipe: 'constant_recipe_0000', Output: 'n30')): // f32[1,12288] name='decode_linear_qkvz'
  %7  = Tensors.Slice(Axes: [-1], Ends: [8192], Starts: [0], Steps: [1], %6): // f32[1,8192] name='n31'
  %8  = NN.GatedDeltaNetStateSlice(%decode_linear_state, %decode_linear_layer_id): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[1,1024,3], recurrent: f32<4>[1,32,128,32]} name='decode_linear_state_view'
  %9  = NN.GatedDeltaNetConvolution(AccumulationOrder: 'current_first', ConvKernelSize: 4, RoundBeforeActivation: False, RoundProducts: False, %7, %8, %w1): // (f32[1,8192], &qwen3_5_gated_delta_net_state{convolution: f32<8>[1,1024,3], recurrent: f32<4>[1,32,128,32]}) !read_write<gated_delta_net_state> name='decode_linear_convolution'
  %10 = GetItem(%9, 1): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[1,1024,3], recurrent: f32<4>[1,32,128,32]} name='decode_linear_conv_1'
  %11 = GetItem(%9, 0): // f32[1,8192] name='decode_linear_conv_0'
  %12 = Tensors.Slice(Axes: [-1], Ends: [None], Starts: [8192], Steps: [1], %6): // f32[1,4096] name='n32'
  %13 = nn.fp32_router_logits(%5, %decode_linear_linear_attn_in_proj_ba_weight): // f32[1,64] name='decode_linear_gate_projection'
  %14 = Tensors.Slice(Axes: [-1], Ends: [32], Starts: [0], Steps: [1], %13): // f32[1,32] name='n34'
  %15 = Tensors.Slice(Axes: [-1], Ends: [None], Starts: [32], Steps: [1], %13): // f32[1,32] name='n35'
  %16 = NN.GatedDeltaNetRecurrentCore(Epsilon: 1e-06, KeyHeadDim: 128, NormMathMode: 'accurate', NumKeyHeads: 16, NumValueHeads: 32, OutputGate: 'sigmoid', PreprojectedGates: True, QkNormEpsilon: 1e-06, QkNormMode: 'add', RoundBeta: True, RoundCore: False, RoundNormalizedQk: False, ValueHeadDim: 128, %10, %11, %12, %5, %14, %15, %w2, %w3, %w4): // (f32[1,4096], &qwen3_5_gated_delta_net_state{convolution: f32<8>[1,1024,3], recurrent: f32<4>[1,32,128,32]}) !read_write<gated_delta_net_state> name='decode_linear_recurrent'
  %17 = GetItem(%16, 0): // f32[1,4096] name='n39'
  %18 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %17, %decode_linear_linear_attn_out_proj_weight_q6_k, ConstAssetRef(f32[2048,16], Recipe: 'constant_recipe_0684', Output: 'n40')): // f32[1,2048] name='decode_linear_attention_output'
  %19 = GetItem(%2, 1): // f32[1,4] name='n29'
  %20 = NN.HyperInject(%decode_linear_streams, %18, %19): // f32[1,8192] name='n54'
  %21 = NN.HcPreNorm(Epsilon: 1e-06, HcCount: 4, OutputDtype: 'float32', WeightBias: 1.0, %20, %w0, %decode_linear_mlp_hyper_connection_hc_norm_weight): // f32[1,8192] name='n65'
  %22 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %21, %decode_linear_mlp_hyper_connection_input_mix_weight_down_inject_weight_codes, %decode_linear_mlp_hyper_connection_input_mix_weight_down_inject_weight_scales): // f32[1,260] name='decode_linear_mlp_hc_down'
  %23 = NN.HcPreDownGate(DownScale: 0.25, InjectInScale: 0.25, InjectOutScale: 2.0, UpRank: 256, %22): // (f32[1,256], f32[1,4]) name='n70.gate'
  %24 = GetItem(%23, 0): // f32[1,256] name='n70'
  %25 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %24, %decode_linear_mlp_hyper_connection_input_mix_weight_up_weight_codes, %decode_linear_mlp_hyper_connection_input_mix_weight_up_weight_scales): // f32[1,8192] name='decode_linear_mlp_hc_up'
  %26 = NN.HcPreCollapse(HcCount: 4, StreamScale: 0.25, %21, %25): // f32[1,2048] name='n77'
  %27 = GetItem(%23, 1): // f32[1,4] name='n82'
  return (%20, %26, %27, %decode_linear_state)
}
%decode_qsa = fn(%decode_qsa_streams: f32[1,8192], %decode_qsa_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_qsa_layer_id: i32[], %decode_qsa_index_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_qsa_advance: bool[], %decode_qsa_cos: f32[1,1,64], %decode_qsa_sin: f32[1,1,64], %decode_qsa_self_attn_q_norm_weight: bf16[256], %decode_qsa_self_attn_k_norm_weight: bf16[256], %decode_qsa_self_attn_o_proj_weight_q6_k: U8[2048,3360], %decode_qsa_self_attn_indexer_index_qk_proj_weight: bf16[640,2048], %decode_qsa_self_attn_indexer_q_layernorm_weight: bf16[128], %decode_qsa_self_attn_indexer_k_layernorm_weight: bf16[128], %decode_qsa_attn_hyper_connection_hc_norm_weight: bf16[8192], %decode_qsa_attn_hyper_connection_input_mix_weight_up_weight_codes: U8[8192,256], %decode_qsa_attn_hyper_connection_input_mix_weight_up_weight_scales: f16[8192,8], %decode_qsa_mlp_hyper_connection_hc_norm_weight: bf16[8192], %decode_qsa_mlp_hyper_connection_input_mix_weight_up_weight_codes: U8[8192,256], %decode_qsa_mlp_hyper_connection_input_mix_weight_up_weight_scales: f16[8192,8], %decode_qsa_self_attn_qkv_proj_weight_q6_k: U8[9216,1680], %decode_qsa_attn_hyper_connection_input_mix_weight_down_inject_weight_codes: U8[260,8192], %decode_qsa_attn_hyper_connection_input_mix_weight_down_inject_weight_scales: f16[260,256], %decode_qsa_mlp_hyper_connection_input_mix_weight_down_inject_weight_codes: U8[260,8192], %decode_qsa_mlp_hyper_connection_input_mix_weight_down_inject_weight_scales: f16[260,256]): // (f32[1,8192], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, i32[], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, bool[], f32[1,1,64], f32[1,1,64], bf16[256], bf16[256], U8[2048,3360], bf16[640,2048], bf16[128], bf16[128], bf16[8192], U8[8192,256], f16[8192,8], bf16[8192], U8[8192,256], f16[8192,8], U8[9216,1680], U8[260,8192], f16[260,256], U8[260,8192], f16[260,256]) -> (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0001 // fingerprint=f72d1063540bfc42d02dcc869a768ece76c33a9e699f9b3a2f27c6efddc16d85
    {
      yield (const(f32[9216,8] : splat(1.0)))
    }
    constant_recipe constant_recipe_0684 // fingerprint=309e50555ec72e52206f3d86777287a3bb5dae71e0ad05d0e4bc475ef59ca53a
    {
      yield (const(f32[2048,16] : splat(1.0)))
    }
    %w0 = None(): // none name='n12.none'
  }
  // compute
  %0  = NN.HcPreNorm(Epsilon: 1e-06, HcCount: 4, OutputDtype: 'float32', WeightBias: 1.0, %decode_qsa_streams, %w0, %decode_qsa_attn_hyper_connection_hc_norm_weight): // f32[1,8192] name='n93'
  %1  = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %0, %decode_qsa_attn_hyper_connection_input_mix_weight_down_inject_weight_codes, %decode_qsa_attn_hyper_connection_input_mix_weight_down_inject_weight_scales): // f32[1,260] name='decode_qsa_attn_hc_down'
  %2  = NN.HcPreDownGate(DownScale: 0.25, InjectInScale: 0.25, InjectOutScale: 2.0, UpRank: 256, %1): // (f32[1,256], f32[1,4]) name='n98.gate'
  %3  = GetItem(%2, 0): // f32[1,256] name='n98'
  %4  = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %3, %decode_qsa_attn_hyper_connection_input_mix_weight_up_weight_codes, %decode_qsa_attn_hyper_connection_input_mix_weight_up_weight_scales): // f32[1,8192] name='decode_qsa_attn_hc_up'
  %5  = NN.HcPreCollapse(HcCount: 4, StreamScale: 0.25, %0, %4): // f32[1,2048] name='n105'
  %6  = nn.fp32_router_logits(%5, %decode_qsa_self_attn_indexer_index_qk_proj_weight): // f32[1,640] name='decode_qsa_index_qk'
  %7  = Tensors.Pack(Axes: [1], Lanes: [8], %6): // f32<8>[1,80] name='n124.propagated.pack.propagated.pack'
  %8  = Tensors.Slice(Axes: [-1], Ends: [80], Starts: [64], Steps: [1], %7): // f32<8>[1,16] name='n124.propagated.pack'
  %9  = Tensors.Reshape(Shape: [1, 1, 16], %8): // f32<8>[1,1,16] name='n124'
  %10 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %9, %decode_qsa_index_state, %decode_qsa_layer_id, %decode_qsa_advance): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n125'
  %11 = Tensors.Slice(Axes: [-1], Ends: [512], Starts: [0], Steps: [1], %6): // f32[1,512] name='n120'
  %12 = Tensors.Reshape(Shape: [1, 4, 128], %11): // f32[1,4,128] name='n122'
  %13 = NN.RMSNormRoPE(ComputeProfile: 'default', Epsilon: 1e-06, InputRoundDtype: 'bfloat16', MathMode: 'fast', NormDtype: 'bfloat16', OutputDtype: 'bfloat16', OutputLanes: [], RotaryDim: 64, RoundBeforeScale: False, WeightBias: 1.0, %12, %decode_qsa_self_attn_indexer_q_layernorm_weight, %decode_qsa_cos, %decode_qsa_sin): // bf16[1,4,128] name='decode_qsa_indexer.q_layernorm'
  %14 = NN.QSAIndexer(CompressRatio: 4, Epsilon: 1e-06, RotaryDim: 64, Theta: 10000000.0, TokenBudget: 2048, %13, %10, %decode_qsa_layer_id, %decode_qsa_self_attn_indexer_k_layernorm_weight): // i32[1,2051] !read<paged_attention_kv_cache> name='decode_qsa_qsa_indices'
  %15 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', OutputLanes: [8], WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %5, %decode_qsa_self_attn_qkv_proj_weight_q6_k, ConstAssetRef(f32[9216,8], Recipe: 'constant_recipe_0001', Output: 'n111')): // f32<8>[1,1152] name='decode_qsa_qkv.packed'
  %16 = Tensors.Bitcast(Dtype: 'float32', %15): // f32[1,9216] name='decode_qsa_qkv'
  %17 = Tensors.Slice(Axes: [-1], Ends: [8704], Starts: [8192], Steps: [1], %16): // f32[1,512] name='n116'
  %18 = Tensors.Reshape(Shape: [1, 2, 256], %17): // f32[1,2,256] name='n117'
  %19 = NN.RMSNormRoPE(ComputeProfile: 'default', Epsilon: 1e-06, InputRoundDtype: 'bfloat16', MathMode: 'fast', NormDtype: 'bfloat16', OutputDtype: 'bfloat16', OutputLanes: [8], RotaryDim: 64, RoundBeforeScale: False, WeightBias: 1.0, %18, %decode_qsa_self_attn_k_norm_weight, %decode_qsa_cos, %decode_qsa_sin): // bf16<8>[1,2,32] name='decode_qsa_k_norm'
  %20 = NN.UpdatePagedAttentionKVCache(CacheKind: 'key', Layout: ['seq', 'head', 'dim'], %19, %decode_qsa_state, %decode_qsa_layer_id, const(bool[] : False)): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n128'
  %21 = Tensors.Slice(Axes: [-1], Ends: [1152], Starts: [1088], Steps: [1], %15): // f32<8>[1,64] name='n126.propagated.pack'
  %22 = Tensors.Reshape(Shape: [1, 2, 32], %21): // f32<8>[1,2,32] name='n126'
  %23 = NN.UpdatePagedAttentionKVCache(CacheKind: 'value', Layout: ['seq', 'head', 'dim'], %22, %20, %decode_qsa_layer_id, %decode_qsa_advance): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} !read_write<paged_attention_kv_cache> name='n129'
  %24 = Tensors.Slice(Axes: [-1], Ends: [4096], Starts: [0], Steps: [1], %16): // f32[1,4096] name='n112'
  %25 = Tensors.Reshape(Shape: [1, 16, 256], %24): // f32[1,16,256] name='n114'
  %26 = NN.RMSNormRoPE(ComputeProfile: 'default', Epsilon: 1e-06, InputRoundDtype: 'bfloat16', MathMode: 'fast', NormDtype: 'bfloat16', OutputDtype: 'float32', OutputLanes: [8], RotaryDim: 64, RoundBeforeScale: False, WeightBias: 1.0, %25, %decode_qsa_self_attn_q_norm_weight, %decode_qsa_cos, %decode_qsa_sin): // f32<8>[1,16,32] name='decode_qsa_q_norm'
  %27 = Tensors.Slice(Axes: [-1], Ends: [8192], Starts: [4096], Steps: [1], %16): // f32[1,4096] name='n113'
  %28 = Tensors.Reshape(Shape: [1, 16, 256], %27): // f32[1,16,256] name='n115'
  %29 = NN.DSAPagedAttentionGated(HiddenSize: 4096, Lanes: 8, Layout: ['seq', 'head', 'dim'], Scale: 0.0625, %26, %14, %23, %decode_qsa_layer_id, %28): // f32[1,16,256] !read<paged_attention_kv_cache> name='n132'
  %30 = Tensors.Reshape(Shape: [1, 4096], %29): // f32[1,4096] name='n133'
  %31 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %30, %decode_qsa_self_attn_o_proj_weight_q6_k, ConstAssetRef(f32[2048,16], Recipe: 'constant_recipe_0684', Output: 'n40')): // f32[1,2048] name='decode_qsa_attention_output'
  %32 = GetItem(%2, 1): // f32[1,4] name='n110'
  %33 = NN.HyperInject(%decode_qsa_streams, %31, %32): // f32[1,8192] name='n148'
  %34 = NN.HcPreNorm(Epsilon: 1e-06, HcCount: 4, OutputDtype: 'float32', WeightBias: 1.0, %33, %w0, %decode_qsa_mlp_hyper_connection_hc_norm_weight): // f32[1,8192] name='n159'
  %35 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %34, %decode_qsa_mlp_hyper_connection_input_mix_weight_down_inject_weight_codes, %decode_qsa_mlp_hyper_connection_input_mix_weight_down_inject_weight_scales): // f32[1,260] name='decode_qsa_mlp_hc_down'
  %36 = NN.HcPreDownGate(DownScale: 0.25, InjectInScale: 0.25, InjectOutScale: 2.0, UpRank: 256, %35): // (f32[1,256], f32[1,4]) name='n164.gate'
  %37 = GetItem(%36, 0): // f32[1,256] name='n164'
  %38 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %37, %decode_qsa_mlp_hyper_connection_input_mix_weight_up_weight_codes, %decode_qsa_mlp_hyper_connection_input_mix_weight_up_weight_scales): // f32[1,8192] name='decode_qsa_mlp_hc_up'
  %39 = NN.HcPreCollapse(HcCount: 4, StreamScale: 0.25, %34, %38): // f32[1,2048] name='n171'
  %40 = GetItem(%36, 1): // f32[1,4] name='n176'
  return (%33, %39, %40, %23, %10)
}
%main = fn(%input_ids: i32[1], %gdn_state: &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}, %paged_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %qsa_index_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %ple_rows_1: bf16[1,2048], %ple_history_1: f32[9,8192], %token_embedding_row: bf16[1,2048], %resident_base: U8[12799840256], %cold_mapped_base: U8[5361496064], %layer_desc: i64[40,18], %expert_offsets: i64[40,256,2]): // (i32[1], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, bf16[1,2048], f32[9,8192], bf16[1,2048], U8[12799840256], U8[5361496064], i64[40,18], i64[40,256,2]) -> (f32[1,248320], i32[1], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, f32[9,8192])
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0002 // fingerprint=96d106b987373a6a25acbeea09f309673ac79cd861c623627faf7657ed604d10
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.0.linear_attn.conv1d.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0003 // fingerprint=fe1bf0eff324cf0c7ffceab3e3bb154d7e607736c0796a671fab3296c33bb759
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.0.linear_attn.A_log', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0004 // fingerprint=4f990eb05e5e48d41eb73a90bac2274639e6967e77be55f389d66082ab7fc239
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.0.linear_attn.dt_bias', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0005 // fingerprint=aab9004eeb67c09ad3e43254eebf737f0a51d31d333ee7ad264357fb72f20f25
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.0.linear_attn.norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0006 // fingerprint=7ff4003cd2f0c669b5d7345304c2d45b9fc8c0ca07c2574244a9cc0829cca155
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.0.linear_attn.out_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.0.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0007 // fingerprint=969720667a30272181f14ab270f4f110244a44a22dcfa19c604dc1a01ee07516
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.0.attn_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0008 // fingerprint=ebf34a318f2d34605f6096d60225f13c76070da2fb8a053e143575ccd5c5d060
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n178'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0009 // fingerprint=0a37a41feaee4daca4e4208995360d137b3a88b03478418f5b34f9813c950c55
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0010 // fingerprint=2671bff7da4c18aaf2a0c8ce983d9b62fa171acbd170aed646b11849cb8f20d1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n181'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0011 // fingerprint=e5beca9f1e3c483ca0b09f8abb92169da2e9befea8e8359edf701aed54902140
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.0.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.0.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.0.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.0.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0012 // fingerprint=da120edd5ac54cdfebd4b13d8f351f8d2eecbdf62774d8e45f0eff5a700be044
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.0.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.0.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.0.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0013 // fingerprint=6a26ee53371d1c98ee44356da81cf79fab8ae2356767b35b141159a6d453ad25
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n177'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n179'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0014 // fingerprint=f3e53e9f75250910c1614a0d3e064a1f177a424ef8ffdb1189b96d630462e33b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n180'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n182'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0015 // fingerprint=773da7dda75befe3e16a6f4a5370e09eb5b6d436d302b78e911524953844ec2b
    {
      yield (WeightRef(bf16[8192,2048], 'model.language_model.layers.1.ple.key_proj.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0016 // fingerprint=54df40773fa209243d1bbe9a079a6e1cb82037e526925162908405657e967c02
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.0.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0017 // fingerprint=b58168ec55d5f20113999800a2f6b7cc2f7b2a38df5282ae722fda1bad412065
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.0.mlp.shared_expert.gate_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.0.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.0.mlp.shared_expert.up_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.0.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.0.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0018 // fingerprint=dd0e10966551a584f9174f9410e399f4ee7921a5afde142f2fa76a3bfac65399
    {
      yield (const(f32[1024,8] : splat(1.0)))
    }
    constant_recipe constant_recipe_0019 // fingerprint=e5afb602b2ea84d754e3248434a8d611252ded3c207a423feb4e3f6682ec4b4e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.0.mlp.shared_expert.down_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.0.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0020 // fingerprint=cb36ee840ef00a3e829c6a44cf17526ae61a07444bc15c85c4c9d9f6cdafddf0
    {
      yield (const(f32[2048,2] : splat(1.0)))
    }
    constant_recipe constant_recipe_0021 // fingerprint=dfa8439ed1549bfec6fbdd9ee2c2ba8d7f6a14af67eb80f598db172ece15ccfb
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.0.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0022 // fingerprint=4d35eaf6896d800fe59215ed105d9e3fe072606e7794baee2ff78e9088b16c8a
    {
      %0  = Tensors.Pack(Axes: [0], Lanes: [4], WeightRef(bf16[8192], 'model.language_model.layers.1.ple.norm_key.weight', Source: 'model-00006-of-00011.safetensors')): // bf16<4>[2048] name='n227.vectorized.pack0.propagated.pack.propagated.pack'
      %1  = Tensors.Reshape(Shape: [1, 4, 512], %0): // bf16<4>[1,4,512] name='n227.vectorized.pack0.propagated.pack'
      %2  = Math.VectorizedBinary(BinaryOp: 'add', PreOps: {lhs: fusion(value: bf16<4>[1,4,512]) => FTT.VectorizedCast(value, NewType: {elem_type: 'float32', kind: 'vector', lanes: [4]}, VectorizeAxes: [2])}, RhsPack: {axes: [2], lanes: [4]}, %1, const(f32[1,4,2048] : splat(1.0))): // f32<4>[1,4,512] name='n227.vectorized.compute'
      %3  = Tensors.Bitcast(Dtype: 'float32', %2): // f32[1,4,2048] name='n227'
      %4  = Tensors.Pack(Axes: [0], Lanes: [4], WeightRef(bf16[8192], 'model.language_model.layers.1.ple.norm_query.weight', Source: 'model-00006-of-00011.safetensors')): // bf16<4>[2048] name='n237.vectorized.pack0.propagated.pack.propagated.pack'
      %5  = Tensors.Reshape(Shape: [1, 4, 512], %4): // bf16<4>[1,4,512] name='n237.vectorized.pack0.propagated.pack'
      %6  = Math.VectorizedBinary(BinaryOp: 'add', PreOps: {lhs: fusion(value: bf16<4>[1,4,512]) => FTT.VectorizedCast(value, NewType: {elem_type: 'float32', kind: 'vector', lanes: [4]}, VectorizeAxes: [2])}, RhsPack: {axes: [2], lanes: [4]}, %5, const(f32[1,4,2048] : splat(1.0))): // f32<4>[1,4,512] name='n237.vectorized.compute'
      %7  = Tensors.Bitcast(Dtype: 'float32', %6): // f32[1,4,2048] name='n237'
      %8  = Tensors.Pack(Axes: [0], Lanes: [4], WeightRef(bf16[8192], 'model.language_model.layers.1.ple.norm_conv.weight', Source: 'model-00006-of-00011.safetensors')): // bf16<4>[2048] name='n260.vectorized.pack0.propagated.pack.propagated.pack'
      %9  = Tensors.Reshape(Shape: [1, 4, 512], %8): // bf16<4>[1,4,512] name='n260.vectorized.pack0.propagated.pack'
      %10 = Math.VectorizedBinary(BinaryOp: 'add', PreOps: {lhs: fusion(value: bf16<4>[1,4,512]) => FTT.VectorizedCast(value, NewType: {elem_type: 'float32', kind: 'vector', lanes: [4]}, VectorizeAxes: [2])}, RhsPack: {axes: [2], lanes: [4]}, %9, const(f32[1,4,2048] : splat(1.0))): // f32<4>[1,4,512] name='n260.vectorized.compute'
      %11 = Tensors.Bitcast(Dtype: 'float32', %10): // f32[1,4,2048] name='n260'
      yield (%3, %7, %11)
    }
    constant_recipe constant_recipe_0023 // fingerprint=2c9652eef3f52683566608554f73d58c502d25ca9276d5c9544e55516aa85603
    {
      yield (WeightRef(bf16[2048,2048], 'model.language_model.layers.1.ple.value_proj.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0024 // fingerprint=df7fe0357c8a724fa6fedc8434e6a1c1f52825d32e396f142d6198dd08d9a572
    {
      %0 = Tensors.Cast(Dtype: 'float32', WeightRef(bf16[8192,1,4], 'model.language_model.layers.1.ple.conv1d.weight', Source: 'model-00006-of-00011.safetensors')): // f32[8192,1,4] name='n263'
      yield (%0)
    }
    constant_recipe constant_recipe_0025 // fingerprint=84eb304cab40b7f93c7e2758d7db2f17a83dbefef413a8d5496ee4651a2a0faa
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.1.linear_attn.conv1d.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0026 // fingerprint=43a555d8e1d6cc29c1aee75ee12f186e5bcb131bdc037cea23a2a888efe4bb94
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.1.linear_attn.A_log', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0027 // fingerprint=26a2dbc474f0c20792c465d25eef395ba25137bed080136de55a85aa33861b95
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.1.linear_attn.dt_bias', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0028 // fingerprint=9bd73211e43fb13f1de351b8bfcb62b8d187029909d3ce9fcc9dcbbb25bf3a7f
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.1.linear_attn.norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0029 // fingerprint=b0b658ad40ecb8ad162af5afbcd9757ad68e0a1f5759e94391610b307c1a1092
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.1.linear_attn.out_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.1.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0030 // fingerprint=9850fed6218e79c5d599eb67a143ee38bb9bb06e1fcb496475402a110b326f3f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.1.attn_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0031 // fingerprint=af064507583af2f8ed6d5591a45e6fd56666c30d96bdca65563a1ac2204b03c9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n266'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0032 // fingerprint=f47f01b9263503e4b10b5320c3da957bf7587097e666adf7130a08c51cc1381b
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.1.mlp_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0033 // fingerprint=0e44ad8c8f47bc9f90c772bb3e846b2c7e376ae241679f8216cebb5fd03bb773
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n269'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0034 // fingerprint=abfc9206c6a62d07a13f98d8565a83bf52f5ba4a7614994f109a3150b8a17c2b
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.1.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.1.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.1.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.1.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.1.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0035 // fingerprint=b12a7036f42190aa15383fad8fc390262c67efe326b8bc09e484ea1370a41510
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.1.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.1.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.1.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0036 // fingerprint=3faf445511c31d58ca5cef7604a55a999e2213934cf753ea27f53dcfb314c786
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n265'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.1.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n267'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.1.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.1.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0037 // fingerprint=3319d2597ff501c5d402a2221f0db1aa111ca418b1daeda46fe3946841cd5786
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n268'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.1.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n270'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.1.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.1.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0038 // fingerprint=ac048534dabe2df877f6a36585ad9582a698a9cc57ee8bcd5b0f8231790efbd4
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.1.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0039 // fingerprint=7e46ec55cf824f306a10c3c6f853eeb66ca4bcd56cc65e83066829db0dc640de
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.1.mlp.shared_expert.gate_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.1.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.1.mlp.shared_expert.up_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.1.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.1.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0040 // fingerprint=2c5518a85901b880c2de30934329439057c7cefc438c6bdc83dad7ae9ac00c46
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.1.mlp.shared_expert.down_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.1.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0041 // fingerprint=289301abc5adec5c65d34757f277a8926a452f8dbccb98c97deaa384a5520f02
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.1.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0042 // fingerprint=2d4717ed8232d163ac48c214b9bddc812de13c0760d39185d6dea1b621a811a4
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.2.linear_attn.conv1d.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0043 // fingerprint=326f077248bb89fb629db588d438a0775254991d51f2c15ef6edb722ffb2df81
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.2.linear_attn.A_log', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0044 // fingerprint=bf1405a9343b4dbcdea93d6609802e770e838392167a9f78760caf2ed9375853
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.2.linear_attn.dt_bias', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0045 // fingerprint=cd562e72285920b1ce8954f3310edd4f667f72317363f8a66f8df09c00eb7a40
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.2.linear_attn.norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0046 // fingerprint=956e3de2f3f1431a1f023bd3903bdc2d15f85b747590eddeedc0cf579613d90a
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.2.linear_attn.out_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.2.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0047 // fingerprint=3ebc85f25c692c1420daecd2882c54e3cfc83a71949c9f50f983ede89561fb58
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.2.attn_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0048 // fingerprint=a2448ad92ab638af99bca9899ae8ff2e81cbd9a0e87360bb0cd8656224676339
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n307'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0049 // fingerprint=0cb9b7cffeb09b449060e2ce4e9eabe1900f0b3ce684852934c69726c13eed0f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.2.mlp_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0050 // fingerprint=26995a3257265e54eb8bd32c1e735b71c32588e180f267a392379b68f349a89b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n310'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0051 // fingerprint=6b10f0e3a4f3962e186fbdb6b200ec4c429895a3fa95a14ab0293764aebea76d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.2.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.2.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.2.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.2.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.2.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0052 // fingerprint=01cb69d85ba9a3beaae8c2d0ae9d0cc4483a5140fc1852953daa2b96574ea11c
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.2.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.2.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.2.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0053 // fingerprint=7e31ea210ce4a9d578cdf5364d0b770a8bc3f50fd0617a4a83c9b02e8a94b5ba
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n306'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.2.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n308'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.2.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.2.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0054 // fingerprint=7c2d2611c1c5a1c934d0439826658a34ad6dd30ab689be02e217d0818913f2da
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n309'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.2.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n311'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.2.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.2.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0055 // fingerprint=89d29f0fd485512744fe155274b553361641ae9ed788564a78ef5245e19807aa
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.2.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0056 // fingerprint=dcfcd72c9c1ceea50e5554d63418a789345baa7b69c4d1ee3e42b6ecfdc3ee1e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.2.mlp.shared_expert.gate_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.2.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.2.mlp.shared_expert.up_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.2.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.2.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0057 // fingerprint=152a84f2c4ff8e444c32159cc28c4e2ce2ed514a976a56e885307febff1db411
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.2.mlp.shared_expert.down_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.2.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0058 // fingerprint=ef7ef4a3430405d17c47f0581fc501aefa3982018e500c2e0712042b3ca3a992
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.2.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0059 // fingerprint=088298983f881b8f7f1d55ced2c6a055ccb4c0daa251c80a5b5bc66f5a0a3097
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.3.self_attn.q_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0060 // fingerprint=122239d550072ab60dfe81915bd1b731060e9f124e1f2bee2f8498aa3a3c4aa8
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.3.self_attn.k_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0061 // fingerprint=14ffafab47f64d8f3f27dc02bbb6a1bfb35fec17f9d1b630c0e2e8564fb2add0
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.3.self_attn.o_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.3.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0062 // fingerprint=8032a06bea9d9cacb7e26f28848105e88970cb2caa66db3205089b493591e893
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0063 // fingerprint=bfee3a02b7e047e872410e8f65bfa398a1028b4c7d888d9a66138ced5e30ddb2
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.3.self_attn.indexer.q_layernorm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0064 // fingerprint=ee780c7de6a6996519647e0c825d7f7979e0f3dcbd7e1de20521c851fdaedda8
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.3.self_attn.indexer.k_layernorm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0065 // fingerprint=786fead4b7e45b797084e859a84bdea2412416bd13e8e7f79fad1cc81450596c
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.3.attn_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0066 // fingerprint=eaecec6f23969cb267f7ebf2ddcbeec9e79c049ed2422d21415f09c0db38cca7
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n349'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0067 // fingerprint=eec05ab296219c5813b0dc895c1109a6fe23ec67718e5dde6c5d72d1da6a32f6
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.3.mlp_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0068 // fingerprint=c74a37830c231f95d00888126f3d88658a7ad7a9d72361cca603a41a168b305c
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n352'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0069 // fingerprint=df9f8f107c8da5bf1bea4bc432628644b580860d77c7c560fc73a2ca66f8ade3
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.3.self_attn.q_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.3.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n354'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n355'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n356'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n357'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n358'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.3.self_attn.k_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.3.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.3.self_attn.v_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.3.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.3.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0070 // fingerprint=d61d555ad14b6da3ce7cbbcd83877630fac3f9d3f793b84a6cc47f79a078dc48
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n348'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.3.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n350'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.3.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.3.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0071 // fingerprint=5db5c24d9f72a1f93d48557a5692a5bea039d280c49ac11483bce181b6bb01c9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n351'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.3.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n353'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.3.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.3.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0072 // fingerprint=be6aa7b1769ed0b0e1a0cb283870eb5a2a3c64fec3f52f9f77db24b937879a24
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.3.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0073 // fingerprint=da9633f9add3c3ef24fcd4dbe4b61c0a32dc14e9010ade4158a40f91071668e3
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.3.mlp.shared_expert.gate_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.3.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.3.mlp.shared_expert.up_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.3.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.3.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0074 // fingerprint=d08af9e66cbd7cbadeb2967c1efcc05977ae7d6e545f88198f04d43fb88fedb9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.3.mlp.shared_expert.down_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.3.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0075 // fingerprint=18304cd377fbd142ee8b4f185d017e87175655f229da560eb75ce3fe98ba659c
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.3.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0076 // fingerprint=7953c4591a51040855d02726586fa9f0988685c14bca2d7636a919b3fb7b6517
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.4.linear_attn.conv1d.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0077 // fingerprint=45b7a711548340d04ce6805f5a4723e17906f7b712efa1c5798592acb73c09c1
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.4.linear_attn.A_log', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0078 // fingerprint=34f6023a0c27cf09395b48425476ef51b34ad9cca9c57b0bfd5563497e3c0f88
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.4.linear_attn.dt_bias', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0079 // fingerprint=de45775a5c4d51754519967f259d0ab3dd5373a361b7f554022b7f1f6885d06b
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.4.linear_attn.norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0080 // fingerprint=c22ef23b0e2348abae7345dc6e850894bb8e850aa67c7c837f4b6ce4dd35165c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.4.linear_attn.out_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.4.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0081 // fingerprint=a88507142d7fffae7c1adefa887e9865e4fa7e8b0ec41d4eaae88ce7ac55d978
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.4.attn_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0082 // fingerprint=7775a42b07fa0c9ece3b6e9d7bbf871dd8c427daac7d3044c3c97c09e9071dc1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n395'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0083 // fingerprint=f954edeb6cb0978608dda682111bf01433268829771f4e2dd26c2da0b7ae9bc7
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.4.mlp_hyper_connection.hc_norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0084 // fingerprint=1cc592a8c7b9f29edef5736559a2770f07d2f07018b39db40960bff6c7d8caf3
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n398'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0085 // fingerprint=4f282c92f4d44a214f52659d1129655874f7d417d66fcea7daefe85323fd3f07
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.4.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.4.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.4.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.4.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.4.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0086 // fingerprint=057cb261b2b559166558407efe99110f859adad70d5ddcf77ed7e6f6f669ed89
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.4.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.4.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.4.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0087 // fingerprint=da25b51ae86eab0a2c80685b370e3011a78fd0725b9e09544ee7c29ff38d1328
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n394'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.4.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n396'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.4.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.4.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0088 // fingerprint=a8db631ec5fdba2980549e91499b11372d7c33eab0883cf35a953cb97a47c596
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n397'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.4.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00006-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n399'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.4.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.4.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0089 // fingerprint=52b632625ca83a2bc974e680491ba90fd1f12d64a83e0223f0fb0c7f3c383e33
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.4.mlp.shared_expert_gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0090 // fingerprint=13939337d4b543bb1dff2989e9ac8d13f2f1e1606f4c8ca5625923a825184ff4
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.4.mlp.shared_expert.gate_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.4.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.4.mlp.shared_expert.up_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.4.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.4.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0091 // fingerprint=a638c62bf9124d22c7b4d8e03193ec09fc87b32d3e687275b015ef636e13b675
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.4.mlp.shared_expert.down_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.4.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0092 // fingerprint=c2886c773764d3434d0072f1b815b5f214df3b46c905a0f51b2d3533fbb01e42
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.4.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0093 // fingerprint=940262837e44399afdc5d5fcc2bf75a8d11e2df6c56de8638c8242d647939235
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.5.linear_attn.conv1d.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0094 // fingerprint=ebbb4524c351d5385889142477a71f076d6ccb4a1152585919eef6ab44f503e2
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.5.linear_attn.A_log', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0095 // fingerprint=75627308da28d7b5cbe9e8428d550aa4b62bb3aeb901a40802a667000b151b7c
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.5.linear_attn.dt_bias', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0096 // fingerprint=7b16a66cfd261ee01c4045ddf1222bf808363f5a8ee808e63f11002913f41168
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.5.linear_attn.norm.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0097 // fingerprint=1144982ae8ffe90ae03bed2a6d09db73a29a83cc749a698cc5ea766e78964e38
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.5.linear_attn.out_proj.weight', Source: 'model-00006-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.5.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0098 // fingerprint=7fb7ca1f24957d4b5234136f65979900a1ebdd2b9dcb97325964e9ef5d53544e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.5.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0099 // fingerprint=fb766de475fab520b1d66205aae8dc23d75c55fb744558cc432faffb72d6c3c5
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n436'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0100 // fingerprint=87ca5501b8ce9f66857a8e9dc1a559a5f078e2674c3ea8c6ee5968855c3990f8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.5.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0101 // fingerprint=313b3cbb1139123da2b9a36909ba2683c40f2e468a0c8f308550b7c7f5564c16
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n439'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0102 // fingerprint=19b9c09431f946f9df1421ce3b0f39b59ede47f66cc8607dad1423377597cfbd
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.5.linear_attn.in_proj_qkv.weight', Source: 'model-00006-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.5.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.5.linear_attn.in_proj_z.weight', Source: 'model-00006-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.5.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.5.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0103 // fingerprint=d599ee8784bf00f336f0b2db1a9362f06dab5e018a77fbe359d455a70ca462bd
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.5.linear_attn.in_proj_b.weight', Source: 'model-00006-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.5.linear_attn.in_proj_a.weight', Source: 'model-00006-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.5.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0104 // fingerprint=2dbc7d2052c8884156b1cc172f4a16fa1e40822a97f9e708945b9bc64fe1f31e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n435'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.5.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n437'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.5.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.5.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0105 // fingerprint=9a631e149a612acce9a66b019ea46e99075285442a423297350f2ac31d7fea22
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n438'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.5.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n440'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.5.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.5.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0106 // fingerprint=971ce16d6dcecf88cf4185759725fe753854eacc3dc7a938127621791cca5ec1
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.5.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0107 // fingerprint=0f0aed9405d27546582d6f12fbdb910605dfe1e220b75e3186eb6104de6e5170
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.5.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.5.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.5.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.5.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.5.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0108 // fingerprint=9692667789c182f87a4083f1d46344a2df1c36915f96d76851f196328333df5c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.5.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.5.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0109 // fingerprint=d4ba95b441d9b3818b8c8cf123a0498454491b014d6bb24169114558642740bb
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.5.mlp.gate.weight', Source: 'model-00006-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0110 // fingerprint=b02f55a7c54ef8df01dde502b0d8a240dc41068fb72cb32018af6d4746ad1adf
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.6.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0111 // fingerprint=b00955d2e0cc180577f8df11d7943297a44f8605cf31e3cee0e91037018afba9
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.6.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0112 // fingerprint=40b5681b9d54487b512e356f530173905d888b4991346fcb93f21560b0953053
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.6.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0113 // fingerprint=0f81d0f1278ff2ab17c3cd874b725dae6bbaff7aaaa9a28a9ef106c2f2a94bb0
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.6.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0114 // fingerprint=1f219db9e4595e66889df874d1e9003c104f041e9a54ab711c4da0b8f7248c79
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.6.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.6.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0115 // fingerprint=dc99142aeee7e2b9ed609c0d7abf6724e0fa6754dc41d5470958e0fa43bd170f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.6.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0116 // fingerprint=016547642ca1d85eccf557a5e6602c80a0e89d0394e7e3cdd875e27482030d86
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n477'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0117 // fingerprint=910158a74d1ca7bf3d82bd063e2be947a3d33af1422c98172b9c3a13537d4b49
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.6.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0118 // fingerprint=40158c3c964382174cad083069de259dad7236cba58b1b125cb8c95c9d3d95b0
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n480'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0119 // fingerprint=d1c83168f5338249b2c3d143eb11e421626b8de9aa780f094a1fe7ff9de4cdef
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.6.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.6.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.6.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.6.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.6.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0120 // fingerprint=7892ef439d328752fcfa6642691d1966c863c7983ac555bb9f7bd94acd9168dd
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.6.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.6.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.6.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0121 // fingerprint=eeb61595601bbd308276d58048ac8241d8192370673c50821f6493fdee31bf3f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n476'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.6.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n478'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.6.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.6.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0122 // fingerprint=470e18eb41920c5b71107ac57b2e961a12f5cdf850d48c2ba3b3b30b3ab3dbf5
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n479'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.6.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n481'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.6.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.6.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0123 // fingerprint=0ef0125c51cac84affa36eabe933333a87c76f1ddfd08d5b93404ef342386cca
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.6.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0124 // fingerprint=48fb165427c08ed7193584b516011bf7d348c9397945823fe9254b2eba487472
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.6.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.6.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.6.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.6.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.6.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0125 // fingerprint=4a4187f1c4dcd1a90cb6c726630c557e7b22726d655dfa8c5d3f00f6cf25662d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.6.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.6.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0126 // fingerprint=44244b9c01c4ffc3f7cd2533f99eb58dc43734ae6de150165234b516d7c92aa5
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.6.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0127 // fingerprint=f4f17f1dd52bf93cf8aa5a1ad345c39a763bd1f4181cc021dbf1701aa109e197
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.7.self_attn.q_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0128 // fingerprint=a07c9a65a2fe6599a568a47798fd60bd2b4d4d1da135e37b89223248441a1e0b
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.7.self_attn.k_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0129 // fingerprint=52af9b92c574a5b86425575763ae85796ff40d561e79c8ec1bb7f74d23d21398
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.7.self_attn.o_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.7.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0130 // fingerprint=a19f6f39b2d768460c7402eca67782e45f9748ee0f6df89b42d841726ed08506
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.7.self_attn.indexer.index_qk_proj.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0131 // fingerprint=e0ca2397d65285f34459b3ed568e8f6d43b7c8ceb4fa5299e6e0353cb60c8459
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.7.self_attn.indexer.q_layernorm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0132 // fingerprint=3b9ccf4daccc6dc8c668bfd82711ac7186aacecd6621008589b4e9c56233331f
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.7.self_attn.indexer.k_layernorm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0133 // fingerprint=2d1d3ce0f66ed96ba706dc3cffc887fb401d9aa4073820bdc5a9874bace1bfa5
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.7.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0134 // fingerprint=7dedf701b491dcd75d33f5bf4debc6d33ecb5bb75bc242ebafd6a6aa71c9ce9e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n519'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0135 // fingerprint=18a1e43c3a70ce8a6594baf90a1d789466ab5712d119e5d1de35b141730fc5fd
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.7.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0136 // fingerprint=d7f3253fdedc83b9a7038eb23d2d35d676e4f2bec74bb3dd00e87445d3edcfe8
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n522'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0137 // fingerprint=138fb1518bf64bffb7211a88f896600686d868c7ed10c43c1bfa3c77d047bd04
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.7.self_attn.q_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.7.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n524'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n525'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n526'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n527'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n528'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.7.self_attn.k_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.7.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.7.self_attn.v_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.7.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.7.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0138 // fingerprint=3f517c56507b1deafba7105a7722c5716eb2e652ca8d2644d63f6c6b834a50be
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n518'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.7.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n520'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.7.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.7.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0139 // fingerprint=2bcdc6f67101248608980eee690533dd3dff517717da5fd4017ecdb86359f1ad
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n521'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.7.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n523'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.7.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.7.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0140 // fingerprint=e01b6be7b2afbbf71c2d1761c58cb3bbf85a27c615ba80b6066fd65f4442946e
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.7.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0141 // fingerprint=569f084777106832fe8b38cbb1a08eef87b7474c61bb6f5c8693a4b262a71308
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.7.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.7.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.7.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.7.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.7.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0142 // fingerprint=fad638aff3996d1e002d12d9cd4c8d58dea7811625fcacb4c7dec8f45ba90eaa
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.7.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.7.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0143 // fingerprint=c17af99923955bd03ef187fc730cf4128c5c4467c1ec2eca26a391351210b047
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.7.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0144 // fingerprint=cf60e75d268dc79f83782f8e4b4a45e44964fbe70861fcfaa472b97de0eb4ed7
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.8.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0145 // fingerprint=d6a0ca0478373007efdc7825f1c819fdab308eb2734f3b897d741d18ad996de5
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.8.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0146 // fingerprint=e698a8f31ccda523a3ef2d989b29fc2f0a2bc5dd813f9a0515872caed13abe0a
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.8.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0147 // fingerprint=2043db9e1b3cd79360f129aaccb4562acd87c4ed9cc30e229c480dc6657db67d
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.8.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0148 // fingerprint=935da80c06a71a76a9799112b563a582e2b8b841e414a101981b960bf39dc148
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.8.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.8.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0149 // fingerprint=71a16e595874c28bb01266e6eedd0067ec83f8e2059ac91a3cfa180667aae59c
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.8.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0150 // fingerprint=ee12427bcb51d9f6c0f88ec1459c425c07fd6a0a02f01042b02fedc799426510
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n565'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0151 // fingerprint=5ad8e2d77c0717027c3227897ca6da5ef4c25148bc9eb514c68c50fee9c6c23a
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.8.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0152 // fingerprint=a048760fd7058f09d54dff0ddead48dda6988e2d8b48da01fcdae8de771d4f7a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n568'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0153 // fingerprint=791e4581976afa5b573a9a06cacc4ab25f92fa35dd89d2f42dae759189d14efd
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.8.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.8.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.8.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.8.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.8.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0154 // fingerprint=7ce2df43cd8a974b3221006324f80c93ee68262993e533987f40284590270141
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.8.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.8.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.8.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0155 // fingerprint=f2d86d03145ce7ab3c514fa96dfadd6994d9f91cc27408418a623d219dcb7e43
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n564'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.8.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n566'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.8.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.8.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0156 // fingerprint=d7171783ad300dfbc9fe5c53829cc904f5702c74e56aab87a0694607999ac9dc
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n567'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.8.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n569'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.8.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.8.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0157 // fingerprint=ec98962cdc633240f04d82cdd00ceb49fdf83ce442996ead211f0f1d874c5e51
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.8.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0158 // fingerprint=0c8b22083182d5cc0160828bc3a9d2c888cd9eff37cad0e53bd0c9fff90f93b7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.8.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.8.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.8.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.8.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.8.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0159 // fingerprint=7f80087ccb8fd2c7318ce538aa4803e9db0671f130d8e43d81ee4a2f9fae891a
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.8.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.8.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0160 // fingerprint=08133fbcb6c1f67304241e284eec80f272cbe61489d525b36706671118131668
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.8.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0161 // fingerprint=2c28019923c6fbbd99c0ce0ca74bc4aac645cefe9f05cae1ae2b43dc32c0e792
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.9.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0162 // fingerprint=fdc91595add66c859daaa59cf8a2443595267630a2a46f0fa8e4fe110ead3902
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.9.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0163 // fingerprint=c4403a659c857483e33626980e3d77fe0168e4e3c3921195ca5bff6227ad1b7d
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.9.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0164 // fingerprint=c4371c14c7e677d10873ac3e406e45f1ef8f790c0edc53f303cd1a40847b8d10
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.9.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0165 // fingerprint=6caa0949b330c983e4ad6dce28c170177436fb0e2a42f5eb71afeaa13d98aaca
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.9.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.9.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0166 // fingerprint=d21dc6cd5b77e49082c4fc3351ea1bd140c59f5052461dbd60a2a4f4f66ce2a4
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.9.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0167 // fingerprint=36aaa913c33e068776782833fb586e4b066820b9a6219511e5f5d12c3608524e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n606'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0168 // fingerprint=a4be19b610e1d74034b1ba4bf5e2aea03fac164d86d158c5451be8601ba9320a
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.9.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0169 // fingerprint=0ac797152aa1de12d9fcda171b4fb1b0db8e68600f5a8b693df7e80096440e14
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n609'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0170 // fingerprint=8bed74954ef2163af3bc2a0a4f2b8558cf6394ae6a147aba71699aaf172e80f3
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.9.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.9.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.9.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.9.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.9.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0171 // fingerprint=dd8bbd18b62b2dd19b7f6c7227c1925635ff455d5fa2aa23ad48934939ac193d
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.9.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.9.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.9.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0172 // fingerprint=0620331b1c4b9d7590b4bb6b695d72d9d7349693eae4a5d56ff4fac2c0916dae
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n605'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.9.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n607'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.9.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.9.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0173 // fingerprint=e411269277f4b48738ac1e8b52f043dacfcea3bbea6303c5db745c2696302a28
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n608'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.9.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n610'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.9.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.9.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0174 // fingerprint=b18bb63d903a3eed964d52bd69353d4b746bce127ad7e888c6896ffdcf8a0ebc
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.9.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0175 // fingerprint=7cd5ba13e2112c736d73239c61421e9319f3ad2b31b316f605b53cfc6e155873
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.9.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.9.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.9.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.9.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.9.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0176 // fingerprint=51fadaed66208859ace9fa17c964682f656c2a1a365f0a9a6afe7ad4f32f59bf
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.9.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.9.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0177 // fingerprint=b27ad32e8a00c1f1feb383915242a21700485557e92214c0dd3b0b52d7124972
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.9.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0178 // fingerprint=7f6b34c5ff6341737e2e9348caa68b89a145a0ca2c42aaa3f6265bf616a9168b
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.10.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0179 // fingerprint=0d35d81d9e37ff84b8b41286e12444eb96c491b80f510529b6a7d54307e53cc4
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.10.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0180 // fingerprint=16ceca7fcda9624ed95741a064d52060ab3fda42248adeff4bf16e51ae3a1f2d
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.10.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0181 // fingerprint=72dc986ea50c75f34c9f4d02d8bbc839095116ceee44d1a4e19e2d63c46ec543
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.10.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0182 // fingerprint=8f414db88e8dd432200f9336fe1ca0a50287b208de306e5758e17bf0e8cc63e5
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.10.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.10.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0183 // fingerprint=d72a6fc419b5517e39fe81816e062adce6148e2ea723f400b63ef92deda23525
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.10.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0184 // fingerprint=21f210708db97960860224c0ab99a8bf2d36167f28f209699e02bd81ee31b6fb
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n647'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0185 // fingerprint=6dda67509723f5cc43121c2cccf36d8d518e245dae8490189eb353da9c7a8322
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.10.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0186 // fingerprint=0b379fa9db2d3adcfcfa8f2588732973575cbdf4633416ed2fdfe9545f719ea9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n650'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0187 // fingerprint=ea4e5446a4469d42af89cdb3d7c328bab3d44f2b4de775531c028c33e9457b47
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.10.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.10.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.10.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.10.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.10.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0188 // fingerprint=22f26330c29d6b0120bec6dafb73f27049fc6e1fd463a0f884e12af674cd6a74
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.10.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.10.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.10.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0189 // fingerprint=55850986c102c511fa252a0565eca0386450724a9c4681191966c5be3ef3e688
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n646'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.10.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n648'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.10.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.10.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0190 // fingerprint=c524545b0184b4a9598d7f46af26539324fbbdad2c9a83f6f8bb1f64598ab26b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n649'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.10.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n651'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.10.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.10.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0191 // fingerprint=04aa43d27e2c6b26047e27306aec0a1d9ba289268b16a79d72a0f34a7ae914fe
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.10.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0192 // fingerprint=00c6fea9c738ea580653d43b9bc261c391c1c5e48e65efee19d121bd226b89c1
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.10.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.10.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.10.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.10.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.10.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0193 // fingerprint=547ab01224852d8cdaea8d1def3b91b6020e30f5d4eb57f7f93ef344f5ffdc00
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.10.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.10.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0194 // fingerprint=5e5574a1b3258d52982b044f560b34687876a38079dacd77cb570e4ad692c7f7
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.10.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0195 // fingerprint=49889fbef389f7d7ec6b7ac8d5fc38940fb0d67ff1a0870ecae4dcacf1510281
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.11.self_attn.q_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0196 // fingerprint=0872cfd53c1487f3138e12ec0bcce7fc00fcccfe872c796e21d554dd386bea0c
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.11.self_attn.k_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0197 // fingerprint=ffbce2dd4038beb654acdf9bc6b509f5bb5389f0ec62caf165a5617434b8919c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.11.self_attn.o_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.11.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0198 // fingerprint=54b28f5d81a62e1334535796dd07efbdbf6b2b35cf10c3f6647bc3776e3e71af
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.11.self_attn.indexer.index_qk_proj.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0199 // fingerprint=42aa125178aad70e6d5552b159a8948118401ea28edd981e929e636d47321769
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.11.self_attn.indexer.q_layernorm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0200 // fingerprint=a4e80dcf56dae39921c90478f27d898a65dea429fe14241444ecd5e5626cb52b
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.11.self_attn.indexer.k_layernorm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0201 // fingerprint=978c7c31ef86a47aa37a6d7b3290a7357242e9b5ec00e9c0ac8227815663238d
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.11.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0202 // fingerprint=b071f192717919419b17419414d38e32c7f210cdf90abe1283a5ea75f9377eec
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n689'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0203 // fingerprint=8365d172117c9337f63b42dde6a2549c6d1638d1515c9f453872f975e625e9e3
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.11.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0204 // fingerprint=db33f44359bb286cd0ac82eff4f38f1e8810d7f198577d0809bd1aea185855d9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n692'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0205 // fingerprint=ef7987345bb80cbaee32a9d2a3d1dca640bc00f90ce8d317159a6b02f545f71e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.11.self_attn.q_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.11.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n694'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n695'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n696'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n697'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n698'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.11.self_attn.k_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.11.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.11.self_attn.v_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.11.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.11.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0206 // fingerprint=efd283ee0ef21685ca09069af9595e03f3ce953c6461e9f00a6bc62451fa7adc
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n688'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.11.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n690'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.11.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.11.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0207 // fingerprint=b6aa5578bba72470219748ea817237d962959fe84070ecfccfece79b0491d257
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n691'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.11.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n693'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.11.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.11.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0208 // fingerprint=77f1172847e5fe28663d90bd9a4b9352dc5f6568b50ea66b6c594c42dbcce1ee
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.11.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0209 // fingerprint=e30383c8219918fc95a3f61105f3db19d0d770e200e81fe5859eb99329719879
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.11.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.11.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.11.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.11.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.11.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0210 // fingerprint=ca317327b8179ead239de6ddb43fc1cd5516aa2f647b46f27302e57b373afa38
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.11.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.11.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0211 // fingerprint=6aa2132a632864dafabbae5ed3a8d678bd91798d676d758e394e3674bc8f48f3
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.11.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0212 // fingerprint=6dd86821d7bd51e8d223a5954b5212c5153978917dbd572eed7a94be2e112084
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.12.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0213 // fingerprint=401c19e758de3a2d6711cc9f05f494ffea382b6a1d91d458fd3d884bae21c2a0
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.12.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0214 // fingerprint=28685133278022c0fa6983a505553c2b5c8c7c512e9b79d6283a285811887be8
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.12.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0215 // fingerprint=f09846b7c11ed9fbedc5fddce7f3ad87c4bc047d67d91f150d90e1cf68222680
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.12.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0216 // fingerprint=e82550e1dd59978e7d0bb80ec73b30283af9441630f783908415a4e3969c62c7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.12.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.12.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0217 // fingerprint=8a1e15e69f44ee45c5f4c9cd41226caa01234e8765d7a30f4c020ab93418b887
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.12.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0218 // fingerprint=023c85d7d3644abd765b59956adf85f5a9cc2b9f322206806ffc3c9e7a81dfc9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n735'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0219 // fingerprint=5547786850902691a4ed02c68616e0aa0fcacffbdde7f138607ba5bdc2a96bf8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.12.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0220 // fingerprint=b49a63c744db21bfa391e329644eab1ba6f6ad29456f95fbbd3594390417270a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n738'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0221 // fingerprint=ccbdc8070480c16c69165120fd2b12731c833ee31d619239aa0e17b41bebab8f
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.12.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.12.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.12.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.12.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.12.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0222 // fingerprint=7d6bc051688181b45010cebef86ac6da0e71d1bd8cc50acab318d5bd30eef724
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.12.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.12.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.12.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0223 // fingerprint=c5f3e0e647cbb8b4166a5dff7c97e4e498922b19b45862a84ddd03e1e59fbf4e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n734'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.12.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n736'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.12.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.12.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0224 // fingerprint=0f5156ea733045eea013f56c3aa7a2f11426190617943aac8fc1861fe8434533
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n737'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.12.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n739'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.12.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.12.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0225 // fingerprint=a623ea2ecc8d5037c5dcac361e2186d19281c31855b77a00e5d910a0d4c30fbe
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.12.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0226 // fingerprint=5febd6cf86b1a640f7f655f25529cd666f68bb02960b8bf06281b65a81ce78bc
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.12.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.12.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.12.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.12.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.12.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0227 // fingerprint=2267923495f792e4ced7fff39344b849c1dd52654366521d94053ebed949f75e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.12.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.12.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0228 // fingerprint=3a14d979b3a58a7ca9f3b3a528ff843ba413c1d789262ca035330f161960da8f
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.12.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0229 // fingerprint=567df36c934fcd723fd6ea1b24c2f70532b5b0ae23cc92025ea3c5813173ee8d
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.13.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0230 // fingerprint=18c1af549345f1e31d9cf20f6be0919d6be4387043370dd370fe12fb3e59b792
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.13.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0231 // fingerprint=33239f46de10ec9b0a89f1127fbd0db8d88133332d177b52bf7e3901750baad2
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.13.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0232 // fingerprint=cc3d5c7653e4f8b06ec3b3efe76546601dcd1297f091e1ac8b4dbf3e2e85273f
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.13.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0233 // fingerprint=e9afcfd953b7b6350d507caae67ee53c6297101e63b70b861cd4dfb9d1b85b5b
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.13.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.13.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0234 // fingerprint=a8e3b97b9c7a4ca9e02c9df6131261ce703a56035e0d2e5db7fede865857304a
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.13.attn_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0235 // fingerprint=7286385425e296374fd76c1f38d234b6d97a64d8f0ee8394378d42a73f6f6a54
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n776'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0236 // fingerprint=55ae3d8a85d32ffc6890f82e3b8e1785e0f6d31a79ca162b38dcc9f1396b071b
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.13.mlp_hyper_connection.hc_norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0237 // fingerprint=697e7a8b6d72a4c72689d3f868091851c64dc81361e0a75d2e35be8bd031756f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n779'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0238 // fingerprint=2e02f356ccea6b8c8ae81c5e56f9857ffd57d63ee2bc32649d7144d65a7eada4
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.13.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.13.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.13.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.13.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.13.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0239 // fingerprint=49330724743bb8bf6146eb6717b16fb3be62e04c01eaebe44b130bba3eea105c
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.13.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.13.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.13.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0240 // fingerprint=35e1c1d601204c5ebcdabbd172f6dcc95943438483fc8bf81eafd4968cdf03ad
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n775'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.13.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n777'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.13.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.13.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0241 // fingerprint=1bc462fa19bd775f60392e71cce114c7fb60ce02dc5eb31be00edc5180c03430
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n778'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.13.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00007-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n780'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.13.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.13.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0242 // fingerprint=5a474a1663a838044928998858eec211399bd73dade4f7b07c54ce6afabe5226
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.13.mlp.shared_expert_gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0243 // fingerprint=b0e2759ac25f61daf47c46ce22299a33f088e80d496a0a8176d6041ecf398aa2
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.13.mlp.shared_expert.gate_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.13.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.13.mlp.shared_expert.up_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.13.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.13.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0244 // fingerprint=1757c5a02c3ae8a44dc2492379e385dca1545a9d213838ca82801db362c7bfe2
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.13.mlp.shared_expert.down_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.13.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0245 // fingerprint=41f3a81e6d81e8a787caab66ba1270decdee76746b56f70f0d2289e828b12d8b
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.13.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0246 // fingerprint=3ac4d980f9831654356b3c91633b81af6082e80fdc4c0b007ef898603f1cc1f1
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.14.linear_attn.conv1d.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0247 // fingerprint=6107aafe8e67189893dd4090d05218c73aeec07010ddb5bbec808d2519488872
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.14.linear_attn.A_log', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0248 // fingerprint=76cc5e16bf84672599419155da3f137d292a8cccebb9fe978e7a9dd495ee0134
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.14.linear_attn.dt_bias', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0249 // fingerprint=1d06f5f87d340ab5ed71072b01aeb58c9f15003c786da7c758d6fe6b7b6ef93d
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.14.linear_attn.norm.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0250 // fingerprint=60e88bab90d3f928da3ab6c46d15b7c4d78fe70bfc1bbbf06b2a50dbb634fdc5
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.14.linear_attn.out_proj.weight', Source: 'model-00007-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.14.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0251 // fingerprint=1f7103e4325d58078485c4099c636fbe3dc39e52b1cf62464a9c27913150c77b
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.14.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0252 // fingerprint=b9713c99b5df7486435b8f900708e8f060fcd89c1b6ffcb2212db220c168a837
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n817'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0253 // fingerprint=3ebfc431b5bf4eff7fdd521b44dfc6c4a5e60919a0adf38be91cf560a1f61726
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.14.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0254 // fingerprint=7c0c751f5d7da317f61ec8ab6da7239e5d38354331d576c49ec0c9f982cbe3dd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n820'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0255 // fingerprint=de42125c306114424886aa376d2d18f3f59e8b3d1d045b27e179cfcb27acda63
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.14.linear_attn.in_proj_qkv.weight', Source: 'model-00007-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.14.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.14.linear_attn.in_proj_z.weight', Source: 'model-00007-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.14.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.14.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0256 // fingerprint=e265c8f263be6e008f6c756bd90ede43944b261222635140290173a6daab3bc7
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.14.linear_attn.in_proj_b.weight', Source: 'model-00007-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.14.linear_attn.in_proj_a.weight', Source: 'model-00007-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.14.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0257 // fingerprint=cc56f97dae18e9526cd2658e5dcc7ef22d50eaf9d70dd3cce9f5e46a3aeea75a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n816'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.14.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n818'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.14.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.14.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0258 // fingerprint=8f9860a4731dd5737b0d0d545c4c76ef97ada7ac4bc11ff6ea17868edba34118
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n819'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.14.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n821'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.14.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.14.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0259 // fingerprint=4d3538eacdab970e3e913b6f74c6aee5d5b94f01e32fb697044c579d89a69039
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.14.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0260 // fingerprint=22f25833dce1754e7f202986c469db5974b51d1df16d61fde2de67d13a9e3ada
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.14.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.14.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.14.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.14.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.14.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0261 // fingerprint=a297f2e2cf08121cff5670e0a1bb015eb01768ddcceff23a46c0ac248d349788
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.14.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.14.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0262 // fingerprint=bf415925b13e7275eb62af3a3803029f5f2884808837380c64a9a23fd691f42e
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.14.mlp.gate.weight', Source: 'model-00007-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0263 // fingerprint=c614c2247cbf487d1017dd95f7be8838393bfc4853e0ace203b4db9172d332a3
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.15.self_attn.q_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0264 // fingerprint=73905417e038547f761aa07c0107cf9fd463c5ec424f47c9ce63c1ad2b44e582
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.15.self_attn.k_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0265 // fingerprint=bd92539a4bed7f852f62e602cd658df9f12393a00febbbc18a93be72fde248ec
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.15.self_attn.o_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.15.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0266 // fingerprint=5c8d230e49091dd28ae6b33909adc6f87ae87a273d8f6b556e95ae4699fd2f2e
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.15.self_attn.indexer.index_qk_proj.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0267 // fingerprint=5d24f8d8d58614d3ecd1a152a24170a4253afc9a676da611ede03ea6f44e6a7a
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.15.self_attn.indexer.q_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0268 // fingerprint=a1b3e11ae4e5022afee85e8036e579fcff5337d9312ec4eb2f753beb0fece363
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.15.self_attn.indexer.k_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0269 // fingerprint=d14ca4e47f66148b6e6dd9347a2705ad05a9e4e7369c42e5d7160e299ea8286d
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.15.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0270 // fingerprint=f1cce84d695792255c1d317c18f900d6c0d7edf39b2d4e9362d176d1cd187b74
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n859'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0271 // fingerprint=e464bf09b4a0a905f3c7571ff64051cb0f0c39bd6ab45976bfc6058b9914e577
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.15.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0272 // fingerprint=1ad0a8ea6a9354b2ce25daf5217a49d3d2d2f7d0aaf1f31fe92e7d5b340a62ad
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n862'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0273 // fingerprint=2a7b5a193cef33d90927921ab1a02042244abb6f7c1ec7bc941121cba96db5e9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.15.self_attn.q_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.15.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n864'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n865'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n866'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n867'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n868'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.15.self_attn.k_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.15.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.15.self_attn.v_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.15.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.15.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0274 // fingerprint=e2f2c76976231139479b0b18c689f2672c9e12f0320ebcac967170c0dd264c13
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n858'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.15.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n860'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.15.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.15.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0275 // fingerprint=3811afbfcf30bfb3b85d4fbb82f5edde9f55b63a8e184743946a0550026fad63
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n861'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.15.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n863'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.15.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.15.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0276 // fingerprint=1c46fe1b5d3b9be0ffaff2a1de3461c8d79182ca3ce89875e9eacf626fb34e4f
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.15.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0277 // fingerprint=e6fb05593a09676716176a28dad0b89ff61618b2a15119792e758c11c6088617
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.15.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.15.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.15.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.15.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.15.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0278 // fingerprint=a48b9553851a011b010bdb0b58ae3ba8ccae4880f914bb9503955f3766de9b16
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.15.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.15.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0279 // fingerprint=1185f8148377d3726fec102058824d34ecafeeda7c1fd9acba5c8af0c926c181
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.15.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0280 // fingerprint=7f04846f5f4b1aa3f8b41a0a0af2db94f68b9494764087e7bf4291c4229c3835
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.16.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0281 // fingerprint=a0cfcdf90479cae8e1033137220f43c884e20725cf76b77fd862fa5c3773c23a
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.16.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0282 // fingerprint=ffc288d724fa41056997468b1dc0c71d7793d86f95224580bfddae7fd0889246
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.16.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0283 // fingerprint=06429220b78c292bd9d71a1ca486a202117c51b45d3f66909ea6d69cb29a5f0f
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.16.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0284 // fingerprint=5b1d2710258b671531fc24adfd65e1cce5381b15ae3d37ef24e4cb083a2d64c3
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.16.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.16.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0285 // fingerprint=1e3fe83e2ebcaaba5e36de8a774b02f9ceb6242e5915f505a3cb5b0884dbde6e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.16.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0286 // fingerprint=82c08c8230cb283dcdcb2cb60efc2ce9677f71f54ce44c37aa3e3f394acfd588
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n905'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0287 // fingerprint=8651ca3a0cd0a510c03f525573851af773ce9f117fa69c3d508490085ca030e8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.16.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0288 // fingerprint=d26764c565268bb13032457ac2d462290dd99ed80ed23235a1ab3bf44942bcb9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n908'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0289 // fingerprint=2f12e96e6101a8339bffc3f465ec98df444e29cce068db1a3d74940bf7b27d11
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.16.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.16.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.16.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.16.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.16.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0290 // fingerprint=c2af7ce9843919612e1a8c9dc5cfd7758e8e819aa41138e23d1a3d5cc124dd7c
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.16.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.16.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.16.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0291 // fingerprint=28aba75d74fedd1327ecd6092105f32bfe7fa8912ababe7a781ac038d13eb150
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n904'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.16.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n906'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.16.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.16.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0292 // fingerprint=27ce3a0ba25532ea8e122b375af7f6de57f7c23e5d49fe569a17b76f52873632
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n907'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.16.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n909'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.16.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.16.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0293 // fingerprint=1bba56149b835380f6d879da49fe147bde172f5d7491874db589a189ae24624a
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.16.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0294 // fingerprint=4e053a9897f62aa3e2dd0b3086a08a4140d95af6d65ddca819e0836c88285370
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.16.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.16.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.16.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.16.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.16.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0295 // fingerprint=160659a53dd2f11dc0eba8c011f454c531880082b226f20f6781d7919f9af8bb
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.16.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.16.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0296 // fingerprint=73ab1616e2052a8ea3bac047b8d3a7353473595b30eb8e9463dd2c415f09f2f1
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.16.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0297 // fingerprint=263172211b318d126d833a18134eeed8bf314defe544f802db7c4b57f339cf7b
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.17.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0298 // fingerprint=e56320a8ec82eed64463654c95199ca422b80c13b9af80caa96936bf7a4140e8
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.17.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0299 // fingerprint=9dc8bf1d2db9e8d8bf789cfab50eab4b466f9b9c819dd5d0d58b8097334095fa
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.17.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0300 // fingerprint=3c4b6314b112101a5e9195bdd65d50271ac73c98d4c0fb5be5e4bd91dc999030
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.17.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0301 // fingerprint=8aef3aa6e8b31d5e7ba68d5e6b11c57a49ad13fa067f8bd5d207256670e803d2
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.17.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.17.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0302 // fingerprint=6721347276a27ab7414f6b24c7e9ce5d1bc7f2b1dbe2ee5208a9281531177967
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.17.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0303 // fingerprint=3d102b26c7349cd8092a225a202786056f422f31e47b2ec38cfbf77c8dc763b8
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n946'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0304 // fingerprint=5ae34b3d885d2d596dc7c6329dfcea6dbc5d2f4978bc9893b1ef2ace39d1c3f5
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.17.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0305 // fingerprint=8805cc361e60ee2b130787e9551a2ec930b3da0e7f8c902e59afe8baac4f7bda
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n949'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0306 // fingerprint=51f93580212933db5d09642ace267fb624873e19ed27173164845e29c959fafa
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.17.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.17.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.17.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.17.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.17.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0307 // fingerprint=a0a287bc5a03263ab3e9e2b2cf1679e4f4710550aa3440bf75bd375be7a3b851
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.17.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.17.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.17.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0308 // fingerprint=fef09d65b274b1f1b8b17a4d0f3fc0329d0fa17fff04753e9bd9364cd0cddf33
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n945'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.17.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n947'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.17.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.17.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0309 // fingerprint=edb1944cf28c00dc61b6990a44c3be672c2911ef49a620e5a53c3c4cfc863cef
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n948'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.17.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n950'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.17.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.17.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0310 // fingerprint=36f53c91cfa8dd16ef4d459ef310a955e6db96a04de462b25a1e1a4a429869fb
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.17.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0311 // fingerprint=397be88337dab8f97c220f265ecbced05ae8524f11771c757d5f1c1a731684ae
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.17.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.17.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.17.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.17.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.17.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0312 // fingerprint=a703a48a78461b7b85e7ddfb89158c0756d828735f82de5ebf5ad4a1f036102c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.17.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.17.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0313 // fingerprint=1338a5823a1a72a0fd41cf6eb1c415864ba8af71b3faa7a74f5dc9a0a97af2a5
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.17.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0314 // fingerprint=1d1254ffb1d4fccabcdaceafc218e035a03fdd99130f24aef6a5bb6d3d11b2d9
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.18.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0315 // fingerprint=35f88dfc4c9201a41789c8e7c0ebc5d67329bcff26141427ae225906ace6fb8b
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.18.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0316 // fingerprint=ba71acd7ea5a44e7c4a38d4f4059290e1579a939bc18c663e9b8f13c16953b76
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.18.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0317 // fingerprint=f25caf978e1b3efaab536fc6b2a2376f38406e520602e4643663ce1aa58f9f59
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.18.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0318 // fingerprint=01fcf508987ed5d63c3afd165ff54ef08a4d06089d5e8d971d47f694fb39659d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.18.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.18.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0319 // fingerprint=4598ccf8ed1e2fd17fd6c70b76935f70bc9cdc7071d2737ed667f4497d646238
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.18.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0320 // fingerprint=3a5378c0b3a3d9877a9c9c79e5be6c5a9fee356d14ef6381df28556613bf5a0c
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n987'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0321 // fingerprint=188a01e9019deb98dc52d8287f0d13a5de2f6b05a1c6d791674294c19293b785
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.18.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0322 // fingerprint=3649f6cac730160e219b6d467b009ba1ec4dbc35d492721751763a2a98679d4f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n990'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0323 // fingerprint=39ced29688126909747eae062316baffceb97529bed77a9d00c0467a626295aa
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.18.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.18.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.18.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.18.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.18.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0324 // fingerprint=54b98f0c4d9f6a82de218af6d986813e23ec3968cf6d8ed070a78b46d2bee937
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.18.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.18.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.18.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0325 // fingerprint=e85508f7efdd200272f8949ba9432a619f020eeb3db40c49a67e3d121f0c39df
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n986'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.18.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n988'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.18.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.18.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0326 // fingerprint=176601331e979464fb360f22282dd90734564d71550f6f200d1acbd648463bfd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n989'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.18.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n991'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.18.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.18.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0327 // fingerprint=c4dfe2ea62a17b27184bec0896a80422037d3d05c79a233094c0813b94d6b641
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.18.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0328 // fingerprint=94720fd04d0e072c14f5fcffc90731f91642e96d08bc7f2225565e83eaf7ce32
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.18.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.18.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.18.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.18.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.18.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0329 // fingerprint=4fae514bf7cfbfa70b4d6150decb60270d4920508c134bb19ce16c808f558f54
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.18.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.18.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0330 // fingerprint=e8d2095d22ed7caa0fb7c606050ec5fc0560f17af1ec2e388dd06a3dec5b9a17
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.18.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0331 // fingerprint=d238cdbce46d1f4820961025ee431f55a571cbe3db0fab3943e5bafa17609364
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.19.self_attn.q_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0332 // fingerprint=1d2a677b4c6dc8fb78dd4c207f716df570fd63522c96e9eb4f845f9b7f9b1cdc
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.19.self_attn.k_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0333 // fingerprint=87a8ac4d888b1dbc8eeb9e4e0b6dc0cab48f03481c5de9a064a192a2e28741f5
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.19.self_attn.o_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.19.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0334 // fingerprint=d92f3e411f2b9517ed90fb110d3d392beac0578bd4d84748f98e9351f518afc7
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.19.self_attn.indexer.index_qk_proj.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0335 // fingerprint=ef36b0ff96ae17b2f5e0e3f2724dfab0993af9fb11da0625eff4d7d905ae98d0
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.19.self_attn.indexer.q_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0336 // fingerprint=a7bbb61744183f3f5855cae6780a0b931369836f8c1fe3922eb28c607df6eb37
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.19.self_attn.indexer.k_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0337 // fingerprint=0c0d1825c2ec02de61803d573910c7b8928fa375343b1f9dba983ebb53eb3310
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.19.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0338 // fingerprint=cb24aeff4b7ccaaca456393ff34a582d4bba38b49b6ecb8b6a7557f15d8d9597
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1029'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0339 // fingerprint=9e0688d3d2f86eded4af46faa51f3a31e675266ae0e7c199ef2e7d0186a9381c
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.19.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0340 // fingerprint=96a2b5c56f21f365e56ee8ab1a906c2f1f04954f6678fa32ba4130f9f50c9d1b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1032'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0341 // fingerprint=d2b90e07e2fd3d61e9ebb5660b3df68519c9108e96b188ab466c0c89710c2f99
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.19.self_attn.q_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.19.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1034'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1035'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1036'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1037'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1038'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.19.self_attn.k_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.19.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.19.self_attn.v_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.19.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.19.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0342 // fingerprint=a96c391d1e78a7d6a98708b98b3cb9c9107fcab0636cc8b1b6a7bda8a63fd0f0
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1028'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.19.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1030'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.19.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.19.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0343 // fingerprint=29e8d2d2cc37946fb08e916baa1b613d7a07eb045305a6104b5c3e1e26997ec1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1031'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.19.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1033'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.19.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.19.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0344 // fingerprint=2910acd4242f6d7508e118e4c7eedfc87aa5fda77710f462f227f690986857d8
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.19.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0345 // fingerprint=fc4d8705337b8e88fc34838d135791321e5ea5b66a924d1d6c828791b4c49d20
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.19.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.19.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.19.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.19.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.19.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0346 // fingerprint=0545b0084bf4cd3970dd84e7f90bc1aa759b534183a3d0348236abd95cb0a4cc
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.19.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.19.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0347 // fingerprint=fc570e04fd59545d365642535e286ca82befee014932eef67270b767ed926d45
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.19.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0348 // fingerprint=e997b3907710413066b7c8fa4480c4f8dd2b7a520772114e45227b4c48d01ced
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.20.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0349 // fingerprint=8a0f787503eb51d0169e767b7c672bbbf2ebb99766c9ae84d017114e8a3c5799
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.20.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0350 // fingerprint=2ccbbd4cbec56cde8fc2b080d46c24e6836b19280b831e6b50fc260dc412bb20
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.20.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0351 // fingerprint=2d1295f24c419b973c2141189a91f59d8c898382beccab51b4dbd2a7b21f4316
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.20.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0352 // fingerprint=f1b09d1d9a1855c573b68d111eef0698e366fb7277cdfb3f066bd02bbc7fbd78
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.20.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.20.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0353 // fingerprint=42f1ea10c870a035f7f71a85a530918e0261e73356aca8ddc53fed6f738c6539
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.20.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0354 // fingerprint=8b8b9c870c8bf59683b35eb73cdf17823ec7c3afeaae45b267e87d0b5fbdd8ef
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1075'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0355 // fingerprint=5adf2f4b68ef034548c104431a8da7c80e3e7ee46b973a35c7c4b68565c8261f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.20.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0356 // fingerprint=794dce59f40956758efa244b011de3fc72ab5145be563fdf3aefedabac1b32a2
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1078'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0357 // fingerprint=a4b5a656b019b0e3cadbe9a5cbb04d366b471892d4a90d7f51c50a170d950d93
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.20.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.20.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.20.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.20.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.20.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0358 // fingerprint=897efabd952a59316d4a931ab226edd41cb27f9c4399a44f79760c555ae2fb08
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.20.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.20.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.20.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0359 // fingerprint=7e234d9cb66b65adcb64209f3af97c7b341e66b2e53eae335ca071f5764b327e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1074'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.20.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1076'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.20.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.20.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0360 // fingerprint=1ae964dfc9c507536844ea27fc500293d846b0a333094b23bfe1139f1cf02e4f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1077'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.20.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1079'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.20.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.20.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0361 // fingerprint=cc104cab8d9c2269d9c8cbde850b3d3c1338cf6b933b23e24760dc521db47c55
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.20.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0362 // fingerprint=75174ac12d7366f300f06d1dfff2bd7e6329472d26cf7d9e82eef972c192f0a9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.20.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.20.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.20.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.20.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.20.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0363 // fingerprint=fc8bbb58ddb169f2a115f11fabef07dafe2391cf99b8bc3a7219c8b5c6961983
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.20.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.20.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0364 // fingerprint=9fa8a0d613f5431ac70d4dded9d6338f592f5c0e145c0ae5ccb3577b94e6df9e
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.20.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0365 // fingerprint=309daf03da558d3185c85becac4a5adceb25e3abd055af6cb763ed266de45552
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.21.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0366 // fingerprint=f1b86cb5f5d3baf475b66c7e0cb7f18b91b148ed090d7beef882e27241c80073
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.21.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0367 // fingerprint=733ef08361d8ed8250760f4d7d6d21d3952c09cbe92ce5400ac1d5375c7eb08f
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.21.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0368 // fingerprint=71e80191909bf84bbd975cc7dd4bf4554e8095eac216c0b1525dff242a0d64a4
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.21.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0369 // fingerprint=bb2a9b4cad21269881ba57e2e2ab797899f3f828fe8bcadf3f1a4e9f02621726
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.21.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.21.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0370 // fingerprint=06c1b6d899504e7ad74a1c1638a85c0770ac206d0b1fd7c770ab589f4e884e64
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.21.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0371 // fingerprint=c4bcc11f4ad67ae0030940e56eb8def089b7be658f90eb9cf98fe4c4c42ba1a1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1116'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0372 // fingerprint=9641bcc647f69688687af9fc51a561283aa03d3c2ff6cc1d1d5e6dbd8a9985e8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.21.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0373 // fingerprint=d17c95114d445bfda82453089f1680497da8b1a386781d9d5aad91b84896f946
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1119'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0374 // fingerprint=782afdc4d9b7bb7fb61322dd4d03fa59dc846b0acaa019366b0ac0a410b695cc
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.21.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.21.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.21.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.21.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.21.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0375 // fingerprint=e6e122ce891b50d9201681a15a1972bed5bacb8e9a7271b97c55ad60c3c6efbe
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.21.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.21.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.21.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0376 // fingerprint=0638b25ed7a591656d6dc1fbbc10c25d9bb5fce3c2fabfec33f6f1abcad58f16
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1115'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.21.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1117'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.21.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.21.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0377 // fingerprint=dbd7dc1bca3878e35f4c8ebded34dc49509f05c7125ec26f17de21bc003a737b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1118'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.21.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1120'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.21.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.21.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0378 // fingerprint=c9f949f2f55960c592865ded8189dcbab787807fb5a1a303004ec18dd87bc843
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.21.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0379 // fingerprint=9e22dfd9efd90dea337e0697d7779029fa8c88b55099b355a563f5e4e9a8c059
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.21.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.21.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.21.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.21.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.21.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0380 // fingerprint=c3c8ee38430324421185670ae8291809af592177afdd79ce7e6ce499854fe773
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.21.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.21.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0381 // fingerprint=69ba34e2157186b0e10c9a8c888e26b8691eafd9b8cf4aca7cc3b9de5390c51d
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.21.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0382 // fingerprint=42a7183e32159f7a0edbb983cb6f140f3ac0c150bf0c72b167073692b44218d3
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.22.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0383 // fingerprint=383b7261264595083b68e6be278089a22ade15fef1e4a5efca56ddfee83fc308
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.22.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0384 // fingerprint=be68ab2bb44ff94e6580083d7867444c996f9e34298461260c5c73f1cbcfbc4e
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.22.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0385 // fingerprint=3ba0dccf97a09d1d9a23014702abf6bf1f83b6239a24d2bac625efeabcec31cd
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.22.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0386 // fingerprint=a0c15b596a50878b890a3f2b5caff701cff0ddfbe50deb6056c917dc2f777799
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.22.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.22.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0387 // fingerprint=f7fd38e3635ac13715ea98864f99af12431ae810f937f6c2dc8b4b71b291b1be
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.22.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0388 // fingerprint=26e238a46697273c2144c23a9cf3a0f9ca03e84c29df8dccd20cea855443c870
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1157'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0389 // fingerprint=0d0b6fad6d664e19398ef4436a04d8306965fc142ef71125941256222f172fe9
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.22.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0390 // fingerprint=9d5d121f57e2c6ede6a0396f9428cd46ad9faee3fc5b2cb194f1e757b5f1b8aa
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1160'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0391 // fingerprint=853d0880f405cbe6c3b05054470ffb3fc2797fae762f66b0ada11d646ad5836d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.22.linear_attn.in_proj_qkv.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.22.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.22.linear_attn.in_proj_z.weight', Source: 'model-00008-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.22.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.22.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0392 // fingerprint=90850880a0165c674f44f4379eb3299270a1da486956d45097a75f6416429dc8
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.22.linear_attn.in_proj_b.weight', Source: 'model-00008-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.22.linear_attn.in_proj_a.weight', Source: 'model-00008-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.22.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0393 // fingerprint=651f0306d989369f9c72c2e19dea44804167c2f579b1c24b4c3471d305e758c2
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1156'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.22.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1158'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.22.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.22.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0394 // fingerprint=2bd73d54730ed8dad9d1c89339651447ccf266cd6cedb56452756abc2d9657cd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1159'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.22.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1161'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.22.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.22.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0395 // fingerprint=2b77bc874e55b772d473719bcf0256703cab165137b576855b31911c7d9293d5
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.22.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0396 // fingerprint=c585c4f0b00fa86afca209bdd081eb0bfc72298ccbff95197c6a79a2ded97a57
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.22.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.22.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.22.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.22.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.22.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0397 // fingerprint=9f147b110ece1b6c9b545e012e1b19590148dbf69e72e254df0d9f3766865d2c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.22.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.22.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0398 // fingerprint=487bfee512af15951930c2ada46b4df9fca08efe9565c3978d20bfafd483dd7c
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.22.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0399 // fingerprint=9720026691a06fe6526f957c320faec08cf4a804591d3e9a572dcf08943e51c8
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.23.self_attn.q_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0400 // fingerprint=672718f5b6111866f2672b9a8a2cd194bc846e7f721f586a903df7385f888829
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.23.self_attn.k_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0401 // fingerprint=88d29df34ee18bcf6a6254a70338b5e9f10f1d5c08c604e8898ba475f570e079
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.23.self_attn.o_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.23.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0402 // fingerprint=67994d7df9d3ba46f852e1f9cb5d0c357c501d1c9739838e2208a1ca0304d284
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.23.self_attn.indexer.index_qk_proj.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0403 // fingerprint=53a3c99eaedb619d869790bf8d587e122e3c77d29f8a504eab5779b06ed039f0
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.23.self_attn.indexer.q_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0404 // fingerprint=41a16b447e917a9d4cb31ee96456fdab6f560e4b6cccfe3176b639e4d67432f4
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.23.self_attn.indexer.k_layernorm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0405 // fingerprint=310aa00366c604e115b5e6b75d817af7dd9ed0c12a6d5e3e40ee54aec6fe634f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.23.attn_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0406 // fingerprint=ce3d194143ed5c2ffd501b51b7f4a22b1f67b5914cf2333389945608fff2ea26
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1199'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0407 // fingerprint=6c6077f46fb5c5f1b2e60dc558f529c8f0ec5db606b1f453a15596cf487b3dca
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.23.mlp_hyper_connection.hc_norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0408 // fingerprint=6a7d42d41421fddc1abf393954388c3a31f21c90630d96b3246b42078f57b3d1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1202'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0409 // fingerprint=1db9451260e3431ca25fbad85abb5f609f9d36174db18cf5a8a3b68f750d4af4
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.23.self_attn.q_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.23.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1204'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1205'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1206'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1207'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1208'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.23.self_attn.k_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.23.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.23.self_attn.v_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.23.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.23.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0410 // fingerprint=88af48402dc3bebc327ea3245f11093d883721787b4d7df87fc4bcfba7c6b3a5
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1198'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.23.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1200'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.23.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.23.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0411 // fingerprint=56b3b084e0654567d99d80414f30f6435f5104b669c09354a329a1206e73dc8d
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1201'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.23.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00008-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1203'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.23.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.23.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0412 // fingerprint=4013e3c9be766a6cedd526909e8d3228db41f47cbeb07a12cab5183a0ce44497
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.23.mlp.shared_expert_gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0413 // fingerprint=2483461adde33a2554e2e31b724da7d3d0699689fe0bbda1b4a54f0ec0c2b09e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.23.mlp.shared_expert.gate_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.23.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.23.mlp.shared_expert.up_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.23.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.23.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0414 // fingerprint=2307468a3c80679642308cf8b7d311bb9d2658312812ab098eb4a0663fc3ef38
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.23.mlp.shared_expert.down_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.23.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0415 // fingerprint=0592ab0495820663db5db536974a3b9a9eabd01f3a3876fb26398de7381e1242
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.23.mlp.gate.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0416 // fingerprint=94419f1214699a567d3f7d5c397c0caa6f98ac57ea883de2e1576e51db032884
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.24.linear_attn.conv1d.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0417 // fingerprint=3f4f7bae4b6423475b68905e019b79d1abad6c68aea5db5084dffcae48dc7fbe
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.24.linear_attn.A_log', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0418 // fingerprint=be2098bc5630ef50a1cb9ab9104018539578b1033d98123f970dc1741fc73d33
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.24.linear_attn.dt_bias', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0419 // fingerprint=b5d01ab4759a1745cd9f545d95889e0b56e62058b806f1bae3eb62bf3d151a88
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.24.linear_attn.norm.weight', Source: 'model-00008-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0420 // fingerprint=ddfdf10bdae661c87f8bfb5f4aca8e2f378601ca8ac1dd3f6c41f09bfbeff052
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.24.linear_attn.out_proj.weight', Source: 'model-00008-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.24.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0421 // fingerprint=74e008d677f1e8e491170a461ee5099bc1206914c495daed18229c67b4221846
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.24.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0422 // fingerprint=57073b3ba28d8c70d7764a0311f8ce294fdee44f5c50970ddc2b8b5ccd653aa4
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1245'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0423 // fingerprint=c334756c638123bb9491d8048005e0d63e62b8c753973e66905a2bb77beab788
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.24.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0424 // fingerprint=df8e984c7b6df5bf4c6e9e9355eea9671fb57461293018741157479451cbfdeb
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1248'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0425 // fingerprint=e52b614ed6192308801ebc3df3731facfee500cec358b55c909b41fa5d1980c3
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.24.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.24.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.24.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.24.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.24.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0426 // fingerprint=feee55d1e18bee0e48693c39628d7b3d2a5a0d9f3820076f4eee9c822e3be3ba
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.24.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.24.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.24.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0427 // fingerprint=48e38c10de183b841d6cb2424b074040a51108857aa7e12bb72277f1c912ee82
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1244'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.24.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1246'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.24.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.24.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0428 // fingerprint=e16958f0939de6faefba79bc05aa9ae786d3524991aa92835d3bf5f16351aa87
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1247'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.24.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1249'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.24.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.24.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0429 // fingerprint=fbc7c46643f2f0af1620ad9cdb403284ec0b6c6ee671618357bf273f72e9dc3a
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.24.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0430 // fingerprint=f01fa8b895fd5be29951380e48be241e4aadd26395471ff72600dbfbe7bb2a52
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.24.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.24.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.24.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.24.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.24.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0431 // fingerprint=b57c72105826ff98ee7d371ee4468fdc87d5ddd260e15db9b7b8ab9be48b00fa
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.24.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.24.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0432 // fingerprint=b7ac9adb8a99e9c90abbf8486133e9deee2c75ba7c563a8f4b0e4d36009253ca
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.24.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0433 // fingerprint=2f6843363f2daeab5ebf4a6e8555d4f11a2aa47aa8322184b891c9de93017d58
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.25.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0434 // fingerprint=3dd02352313b9190a7f61dc4ea2a5969da51681c4f2a1431729be46ee28a792c
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.25.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0435 // fingerprint=e7778b7fde5d86c7a2807f180d8f326c680e639e25cb90fd3700814fd20ee56e
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.25.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0436 // fingerprint=23ceb1c068015bba2f125b95e2695a93181ed5dd1c825a807e32018e14a2550e
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.25.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0437 // fingerprint=66bdb88f84d82f9a279addaaee9ef94504da46fc06ec5804c2e637e65591cadf
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.25.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.25.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0438 // fingerprint=3b47a1f056377b8139b3b2ac82c61130fbd362e9290213071e54a4cbdb725c66
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.25.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0439 // fingerprint=ca4e303ca8bae7a0283e92b40c726a9b9681c420c8e3de4c6a958a6e20c04c32
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1286'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0440 // fingerprint=2b90bd42d52902bd4093d022111b91c91384c9503c4940fa43cbcb4bf97bebd8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.25.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0441 // fingerprint=8c1e97f3052a34edc8571c84bea3455a3483655f4161655b981cc595ef87648f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1289'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0442 // fingerprint=ac22c315ee90e65a93a1f7f2d80644b526e0f347372e9f068462a67e6de8d189
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.25.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.25.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.25.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.25.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.25.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0443 // fingerprint=4a46de7f9008dcdf1e21921c5593e5d617e46cc823010c727306417be6372889
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.25.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.25.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.25.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0444 // fingerprint=75c1c1f568dcd9cd2747350b1d8a7a32b011e0bd3cb3976e15f8ea4be0cd0424
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1285'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.25.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1287'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.25.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.25.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0445 // fingerprint=d58ba4a7fa35e3d12b17a8fd4974435490f9cee44b5ba4375a78a0fcfb92f5b3
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1288'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.25.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1290'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.25.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.25.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0446 // fingerprint=96c0f8100fcd757bc5a67706800f9565585f648d498aad5ba078da1e8ad814cc
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.25.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0447 // fingerprint=52a6d1dbe68cb8d785ad1f27862db53e00bd09e4507ef87c75b3fb0bdaee6f4d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.25.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.25.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.25.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.25.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.25.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0448 // fingerprint=6ff9f435284fce4d6b2e69da9b57ce695f5b6d12daf69a8a5dfebe63058f2ec4
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.25.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.25.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0449 // fingerprint=83f6c01ccbd39e2c2970e46baa5d7db0339685b0786b03abf3e441eb3f14a373
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.25.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0450 // fingerprint=7ad94e33ffa9ee536fd4f49b7d48315e028c4b135348a9c6975080acf6f6d038
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.26.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0451 // fingerprint=5419954b12588aa37444712a9dd569ce091ec30d44bea1a30be0b278867a9afc
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.26.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0452 // fingerprint=6736a0adde97df1dbb377fb9dfc85e1e5da700d1f8a6a6de03a3c558a61b7826
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.26.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0453 // fingerprint=2720a68a13679386f7509421365d9b575b0d571de5d06ebd3e0e67169ec55f92
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.26.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0454 // fingerprint=f3f47c3126268b65c737c408859e419524d7c0ba458c3d38924f9b6ba8a519ab
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.26.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.26.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0455 // fingerprint=68349a53819c6fb9408120179f910328b087cf2f33cfc3be5cdf4c1d54a3f179
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.26.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0456 // fingerprint=52f03eb00a7db16d722d17645d3dcd6d06f509513422d18b86c3a163b2424acf
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1327'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0457 // fingerprint=6991cafef6183ed59466548732513b50c1e6ea94f252b160c2e9022d2b1f1662
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.26.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0458 // fingerprint=dfd899ae9f9f242b51c0950161781a236352268c391bc6d89bfdbf453f56ff1c
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1330'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0459 // fingerprint=f253a0b17124457a9761c26d3d1616b34018ead1ebbb17ff3f002f39d3068345
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.26.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.26.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.26.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.26.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.26.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0460 // fingerprint=fca7aa333bbbd446ae7deeb272e99d6635b330c33fbe7ea4b79267c5dd48030a
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.26.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.26.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.26.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0461 // fingerprint=4a8ed87bc623ffc332d72287c20677054bbd0302a5860e398039015822bddfb3
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1326'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.26.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1328'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.26.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.26.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0462 // fingerprint=abe94c1fa06cc3839ba5a6f7fc2ef245c2f92d0d112d0df31547d2b655242c4d
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1329'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.26.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1331'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.26.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.26.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0463 // fingerprint=807e0dee6cecbacc6f2681b085204a54ef24c320faf0e60d8ef5dfec9a2ac035
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.26.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0464 // fingerprint=93c09a32cdcc02ac8ca6a387c84cb92a38d70f5e5fd2d0d9de7a973ddc8e502b
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.26.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.26.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.26.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.26.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.26.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0465 // fingerprint=08ded94be51590b8f2002fa42d7de096f9d22c7ecc57127db4bd2e49715c733d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.26.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.26.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0466 // fingerprint=21ed6b0d34006fb88121c3a45ed4f2676822d6ca57eff28346d972e53db3cd66
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.26.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0467 // fingerprint=3e4265737a2f472489c1c791838e6f3efa2106252b63aa9f758f66dd1379f107
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.27.self_attn.q_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0468 // fingerprint=ffd82a431827b59f7d5af635682836bd3fe13b3458899c6bde0685aee368db01
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.27.self_attn.k_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0469 // fingerprint=aedbd3c2bad8be32aae12e5d8153765dbf1b052fc3ccd540d5eceb57edd0af8e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.27.self_attn.o_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.27.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0470 // fingerprint=20a0dae3f9a221e57c02696ea974ed770979f3a4dbe618aff540bde589c2c5c6
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.27.self_attn.indexer.index_qk_proj.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0471 // fingerprint=9ce4b9f7f20758568f6ccb3bf9cac1f2c060e04fee6cf8146609a4f003d1bbfb
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.27.self_attn.indexer.q_layernorm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0472 // fingerprint=d366c8a5b8f9e041f3813ecafe0b44421956e0b07fd9ef4a928b57b35f300d3c
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.27.self_attn.indexer.k_layernorm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0473 // fingerprint=77a7d041804fdcff25f27eae2cfba4191a6a5f2715768a8616b958c23afc67c7
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.27.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0474 // fingerprint=d49010d3a5d02c44a79bcfc16894b9154b72121d9f4dd895a302842da90001f6
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1369'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0475 // fingerprint=994383c667fb925edda311840bcb5d316ecf009596993db4db1763c5c52a6b1e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.27.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0476 // fingerprint=3521d2df14709c262f22c1043ea5807723e03fa67c86ec1dc9c46a921916bc6f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1372'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0477 // fingerprint=c8f64ebf230533ce751b7437775ea248885adc0aae69ed2dae908446c0893f6e
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.27.self_attn.q_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.27.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1374'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1375'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1376'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1377'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1378'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.27.self_attn.k_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.27.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.27.self_attn.v_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.27.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.27.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0478 // fingerprint=5c1f3623b3a1be06e69831a932169addd517e7ec2fbb70005eb103e9ac1e0cf9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1368'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.27.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1370'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.27.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.27.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0479 // fingerprint=18a637edb97d867723d54e2f56d007cd16f8340cb6414872b9bebc772a09d3be
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1371'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.27.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1373'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.27.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.27.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0480 // fingerprint=2c9620e360b3e14f24dd885b0854664262aa6064424984f85dbe3d4ae6c83d99
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.27.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0481 // fingerprint=2c8afb01c007cae1ddd44160df7cbfb31140edff5e3ed3b5c8c674945de24001
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.27.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.27.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.27.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.27.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.27.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0482 // fingerprint=60396f959fb5868e3e10d8b6d82b9fae8b2c5cc191daaaadff44c7eed5b8606b
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.27.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.27.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0483 // fingerprint=fdc878d7a91e4c78238a4159f72a5a878b94cc581511f63123ace87d5ad177f6
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.27.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0484 // fingerprint=f5c176dfd35d1d527d1060b06d53a57d3e26481066d21863d358df2397e111d3
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.28.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0485 // fingerprint=7714e780fdcd24b11c755ff60edcbaf34d2343097593de051822005552002201
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.28.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0486 // fingerprint=a0984cf1faa61b9f9285a82f8d3fb4ee792b4fbe0b681ce0e36aadc07c3d2247
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.28.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0487 // fingerprint=4ceceac0ce14a91897f5e45c7872d0ef2e27427c995435b4df1a0cea630d7a6b
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.28.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0488 // fingerprint=0197586e24fd7b3304e96f659b1d9a4b465966bd20d1c69b560b2e74de082a2d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.28.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.28.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0489 // fingerprint=efa10d8e93595a0d30a7c5ff400a4dda925d103e142e361d7ac37e253c76ada3
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.28.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0490 // fingerprint=c5e6f8771827477632e48e2793d2426500e8761917877eb948299e58a5fa4be9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1415'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0491 // fingerprint=e1a70934fc54364075eed2379fa7c06a8daf5e3005c10f3de566eb3efa6a9319
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.28.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0492 // fingerprint=b5b13d64656598b03d413d66754798ecfa4de0078f0127b5c5a3426cf1e87e2f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1418'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0493 // fingerprint=6a3555cf72a1180217c6dda9d4eb4773de66dd68c66fa19fe7245c8ef7c4faf9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.28.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.28.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.28.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.28.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.28.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0494 // fingerprint=36800f95f0929bfdc603ad00827513a343f6cb176ada3d6928a78a9ddd58db96
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.28.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.28.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.28.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0495 // fingerprint=8beeec790b2ecb2cab6bf5e1d7de32cf93cc6a1ca9e9258f4ac0e9182411bdc0
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1414'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.28.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1416'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.28.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.28.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0496 // fingerprint=89e6a479bedd1d648ada40151a3ad48986d7f5ce24980b5b0fec98ac573f2cb3
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1417'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.28.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1419'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.28.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.28.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0497 // fingerprint=a779133b729c947ee8dda2cfeddaabd96eba839750ae829ec3dfaa6e2b01fedd
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.28.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0498 // fingerprint=6dc1acab0a0871f486cbb0b2c51d8ff7970bfe8611c7e18f5126fd1c86d5ffd8
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.28.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.28.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.28.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.28.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.28.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0499 // fingerprint=1704e5b0b377515d78fc1b74274f9cd417d1b2a2fff966496eabd0181d85cb19
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.28.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.28.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0500 // fingerprint=a2b63d6c1c1c0105beadd4fe67622de4fb29c7d1c70a814387542f844742117d
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.28.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0501 // fingerprint=df8bbaf7c483aba620169263d71bf9663936a170ab0bb7333858fef33dbb39ec
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.29.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0502 // fingerprint=20c25f4cb16cc76f6815ccf48caac681911c212afd387bfc95df51f2f770b401
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.29.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0503 // fingerprint=911789fa47705c9cf0bcc54b16af7e1c44ba5cd846053ea9dd4612393359c91e
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.29.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0504 // fingerprint=86015f218c4d552fa14a3295a14f49efa88998fdbe30bfae8d6e5693b485f2fa
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.29.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0505 // fingerprint=dea1d2dc913cfc0d1eadfc2dfc8109ef30607b5e26ba064abb7d3cadfef620e7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.29.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.29.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0506 // fingerprint=ec6ad0e25c6a7c9efa38be12bcf97c4dedf3d2359bcee5593c1bc5fb390f7ead
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.29.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0507 // fingerprint=1a3e43e63ea2e532d2c3137a630f236539ec04b5f7c6be14ce8a2021851b4e63
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1456'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0508 // fingerprint=cec8c816a3b1ccf724394807e166b1e7f2b5b0499e7adf305ce2bd2334b823e0
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.29.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0509 // fingerprint=e4d9d150bd9d1f09d6e9df295c2b94af8758f698640587f53f939fe364cac962
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1459'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0510 // fingerprint=f3350f17baebd5de6a18d4b716377d3a57d3c8534c4a20089c8a0f0ff4e6c9c9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.29.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.29.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.29.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.29.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.29.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0511 // fingerprint=03d29788da4650b20ab85e9c45d65c8ecdd9f91c5352546bf302ff354f756ab7
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.29.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.29.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.29.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0512 // fingerprint=6a86d889f58b60a3a62e73965c90e71884bad93eba367651a0c4abaa1c0d9dc5
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1455'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.29.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1457'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.29.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.29.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0513 // fingerprint=091ad52e1f5c05a22f2f46a2f139be0588ac4cf734e4aae7061899f45786c6d7
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1458'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.29.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1460'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.29.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.29.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0514 // fingerprint=2ec173c43b38306d3a03030d5442b19cd528899be4a2b36d68e0d77e4077bc9f
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.29.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0515 // fingerprint=f564d44e97c554d2cdc09d6141b6f6477c468da5703f40a5fe3e918f1e2ba6e7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.29.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.29.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.29.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.29.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.29.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0516 // fingerprint=9297638a7f3c3226f82c8a4062c00dbb1e24322a4a88b909d0eb079289914faf
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.29.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.29.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0517 // fingerprint=48f1c3da03eb3760624a559bfd67c049acd33e48708fb9ae4d24cb5c712d06a0
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.29.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0518 // fingerprint=7c691fe5c9a8ca3f5ddbe22c6b56aa5eb2a6b8706a3369ba7ebb78cbeb3bdf81
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.30.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0519 // fingerprint=c4a68d345cb0e2a2d0736335e8e90861cfa9ca4f9c6fad317c2ad56d1279c09e
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.30.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0520 // fingerprint=af00efdeb6b0fea584e8037db74abb78cf2dd3a2523970a86d3ab541d813a3c1
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.30.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0521 // fingerprint=71d2a8e5828e1d98f40fe8bd6cb87e7b7579ac4150c096c085e6ec5410d20507
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.30.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0522 // fingerprint=f22139d96f23cf57b452ae9fc813515057569ef3692432490fedcf355faf3e75
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.30.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.30.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0523 // fingerprint=15428abe45dcc91564d2356f8ae6285f2dbc73dc4da4cef0cb5649d7cbbdec3c
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.30.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0524 // fingerprint=d6ca961bbab6210f96aa482ac39bf96e233bc6120b4ab76fe1493465c75cb54f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1497'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0525 // fingerprint=59ef914bd0d8c80a0080f8a5f3e2ffe330ed1b1c9721d2b32ea47db38c8c9264
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.30.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0526 // fingerprint=33c2d5591b7a1e99ae16753919c0ba41f06646cb5729f32a912a2fb2d2ccb1dd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1500'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0527 // fingerprint=2571d51c2f7aaceea4abcebf2a6a925a5da31ad713073ecc0c9b61c30697e69c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.30.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.30.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.30.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.30.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.30.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0528 // fingerprint=e7ad94802df61cd0bae09356d5c53ba66f8a00622b746aebf875fd1b17a21dbe
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.30.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.30.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.30.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0529 // fingerprint=510f798a73b58fe0d55545bd94286f9e7de0028dffe77e8705ab540eb49babf9
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1496'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.30.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1498'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.30.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.30.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0530 // fingerprint=681db7569d77655a7dec662ba268789a9b392b635eaecb18309cfa40fa35d9d7
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1499'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.30.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1501'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.30.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.30.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0531 // fingerprint=383d676ac726c6bc2691a4883acdc83fa56373cb79b5b948eb77540d12ab651b
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.30.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0532 // fingerprint=8815d6de44e719121e520e90c172611f3f30f41d5fab8c3d62f9b5f94ccd4fd0
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.30.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.30.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.30.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.30.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.30.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0533 // fingerprint=bf2004f935526ecb82eb4f93b1f16e03f3511f0bd913b732df9929f08f9f8535
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.30.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.30.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0534 // fingerprint=432759e262e4a53290bc80483a75e82b520334911a804043abf9e5b3174a6c78
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.30.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0535 // fingerprint=3650b78852913d4ed2bbe203ac12c77bc4961f3bc522b65d2dc43ec43d14171b
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.31.self_attn.q_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0536 // fingerprint=237ef3f4e44a71e78c8c0872fb768c9a28a17b1940da8a0c7dd15b42e9880df3
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.31.self_attn.k_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0537 // fingerprint=44f034a8ad1f9423571edc46ed8de2929a84d2e5b473fb49da80a4f35ef82cf7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.31.self_attn.o_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.31.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0538 // fingerprint=314ab422ca0c54ef1d9f44f3a53cead512ffb32e4d0336280423f1bbf796ca5d
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.31.self_attn.indexer.index_qk_proj.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0539 // fingerprint=17c5cbe0b30212945d62fe4a6caf17c52647d51c0d5ba322fdf13250c15ac22b
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.31.self_attn.indexer.q_layernorm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0540 // fingerprint=4a3cb0827502d348c04cc553a075e5de61b7210cf3a116c051815aac9722ee6d
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.31.self_attn.indexer.k_layernorm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0541 // fingerprint=bfb5a811dfb430e8998043ec966eea41265ff2ab67bc85a2c5f23f2157a41540
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.31.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0542 // fingerprint=a2a09ae2974ddcee32dcd896b9d11d4ef24d41c33aa166104939e948aa7fea05
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1539'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0543 // fingerprint=653f70e0fdf17a7e6fe8316f4ea16102d65e9ca63fce0a1beaa323eb205c3b86
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.31.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0544 // fingerprint=0b08c0ba60458a12d0c4a1d2daeb03821668bbeb51fa1adff8fdf98a11c75817
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1542'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0545 // fingerprint=6b93138df3aa196369bd09635962728747a5cf326dd4a21b3d382c57ab39c5d4
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.31.self_attn.q_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.31.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1544'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1545'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1546'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1547'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1548'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.31.self_attn.k_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.31.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.31.self_attn.v_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.31.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.31.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0546 // fingerprint=b093c8fbc0036e3febce2938302c2530b6cbd2b76a33ea32fb22da24d685d580
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1538'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.31.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1540'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.31.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.31.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0547 // fingerprint=7ac3d61b3174e7f169f425b7add81ab2a51b0f426c83fa2016ce5e637de18acb
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1541'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.31.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1543'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.31.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.31.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0548 // fingerprint=e3f3dce2222d50bb9d513db91484c3ca575abd2673241f1aa2608e1dc424e76e
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.31.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0549 // fingerprint=51a816a6206ce03e09b1812c31c2059117f264c772bda2ef8883ec669c36efb0
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.31.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.31.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.31.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.31.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.31.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0550 // fingerprint=f7e384e36484603682c586f361378a7715ccd2087b20c54d10f0fa28fb9d3b30
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.31.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.31.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0551 // fingerprint=3d191f315d93f578e9592f94321b63bb4bda543f6ccf2ddbc6c11e05ae02d6d4
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.31.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0552 // fingerprint=d26b4a3c737d30faf3f7a2be97a54eac0ba58d4e75e58bd777db8b70b05a5d14
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.32.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0553 // fingerprint=cf381f770c833d458ccdc3d79a0c9faa8e5bd46b17e9ecf9529b4fc6c8da61c5
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.32.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0554 // fingerprint=77654547e1f28466fb47adae7658049e9825a84beb0f5210311647b860bbf011
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.32.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0555 // fingerprint=08a3b7b941bea3b39c19709a2e2a1abe54011ac851906a422a6475356f3781bd
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.32.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0556 // fingerprint=6187999c335e40607dfba051d93f76832c2539e5e0d5341df56cfdca411acf06
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.32.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.32.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0557 // fingerprint=ddc893eb57858e51520945557d3bbc49f9853d77c436a9b361050d6fdb357ea8
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.32.attn_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0558 // fingerprint=0053b4adc1a70ecaf53e48e22358cc52b0ee58a2d1adca71058d171e07c25d3e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1585'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0559 // fingerprint=0cbdcf41bf65466af1cb0ef0151bbbff88dda280e7c613ad1cd1e06cadbf5c2e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.32.mlp_hyper_connection.hc_norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0560 // fingerprint=9c51ae669b64663c1dc544abf18152eb6621b11beef785a5af5e5b4b4cec17ab
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1588'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0561 // fingerprint=2c55f41df1592a37569aa1f927e670aa44e2e933d89c2966c4d92aac9d31fde8
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.32.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.32.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.32.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.32.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.32.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0562 // fingerprint=9d4dd1373eabda450d56b7aaedfc134024bdcc12765b2f0ee03bd372944b8e6d
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.32.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.32.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.32.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0563 // fingerprint=7590977b56b070fc158964e541be3a1d98ccbda0dc8b9fb845e38953bdeafb54
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1584'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.32.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1586'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.32.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.32.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0564 // fingerprint=b2ad7010dd2e0b0402538fcb345d44f9525d0b4aaa6ecdb6314fae4d03f2a8e6
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1587'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.32.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00009-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1589'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.32.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.32.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0565 // fingerprint=ab9ad7c0433d346db051fdd5ab7618927399df8459f6eeb68cd80a82de2a0318
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.32.mlp.shared_expert_gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0566 // fingerprint=223029a665b48fa50b6e3d1ec439eadd267528258739b5b0390f47720f83f254
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.32.mlp.shared_expert.gate_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.32.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.32.mlp.shared_expert.up_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.32.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.32.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0567 // fingerprint=29938d7795c369b27fc64707efd8896d8bf1f03db2b16c82fad35fb6578a2411
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.32.mlp.shared_expert.down_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.32.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0568 // fingerprint=25e429df1dea1f00a2dc81b1c04f274aa5e8a3c38394cf92b771c00f646a5b88
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.32.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0569 // fingerprint=5ec65ca911a24bcf7a5ad2a23a8bc85caea48cc110cff09ef1d3bece6f78fc30
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.33.linear_attn.conv1d.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0570 // fingerprint=3d7bbfaa6c268e5d51a6fc754be0ea269d873503dec76084eaa36214290af747
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.33.linear_attn.A_log', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0571 // fingerprint=8514e1387c5b18c00abaa955d511f4dc7b19af44608f168461f42a4ac07c2d47
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.33.linear_attn.dt_bias', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0572 // fingerprint=c1f21a0b53f6a901307d3389515f0c073925f502ded03a3cd2d507e4d11154f2
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.33.linear_attn.norm.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0573 // fingerprint=3cf724bf3f69692b9354affd5ef6e7bde0b8371b16e9869d4b51a137555edc91
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.33.linear_attn.out_proj.weight', Source: 'model-00009-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.33.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0574 // fingerprint=a0f75a5b9cfb0fcfecd832151728615e1fe6af2f2b7220e4fa0d7dc8de89ee55
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.33.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0575 // fingerprint=5b8bd952d964220264ea263eae6b2ec8fb3bcce813946697bcb4ef210306886a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1626'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0576 // fingerprint=dfcfa4449c60357be01866ced069e2acc007cbcadaf60452eb43e40de4172ce4
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.33.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0577 // fingerprint=4b296b427bfd210df4f9b6c6dde2b870b141f16145652a2d8dcfada284405195
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1629'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0578 // fingerprint=34dc44cd15ee59f503848080d257ade13453429bed04712df084bae74041523c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.33.linear_attn.in_proj_qkv.weight', Source: 'model-00009-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.33.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.33.linear_attn.in_proj_z.weight', Source: 'model-00009-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.33.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.33.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0579 // fingerprint=5077b708e610c6cc072d08506b4e87bcc7617edfa0eff43742ccc4911e2c8942
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.33.linear_attn.in_proj_b.weight', Source: 'model-00009-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.33.linear_attn.in_proj_a.weight', Source: 'model-00009-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.33.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0580 // fingerprint=3e926ca560a6d28eae1f82bfa75a0456dda92d74dc996abfdfbe81054de43255
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1625'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.33.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1627'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.33.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.33.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0581 // fingerprint=b6c00ea6085ef583619a06ca74b753b602fbabcfc25de5bdc33254bc0206d0fb
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1628'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.33.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1630'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.33.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.33.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0582 // fingerprint=02e12e7464b8788a79da4e65caec716040e41b10853d9bc2e1c1996903fc9f32
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.33.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0583 // fingerprint=fa78d4be6feea34084b5fb1c7fc8c2bde2d31e02eaad096cf057283ecae230dd
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.33.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.33.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.33.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.33.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.33.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0584 // fingerprint=6a8eee30b22d2de4eb83b0da8f2a14e91a165e4d393f1b0d874a0d5819fe8b75
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.33.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.33.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0585 // fingerprint=8bbd3fcbcf431ce17012e99f0afe318fc162fbfaabdb3136e59a3273d55bd99e
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.33.mlp.gate.weight', Source: 'model-00009-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0586 // fingerprint=74fbaaeb9d59479501cddae448bd48937f4555e96db45494e61a6f750dbd412a
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.34.linear_attn.conv1d.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0587 // fingerprint=89bbeebd1e6a320178ab1fd34214a43d2690277ac70f6d2c5290fbf2c71ec744
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.34.linear_attn.A_log', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0588 // fingerprint=95231482635c315810dcc40b91c5ccf4027d760219f6c24be712251ac62be7f9
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.34.linear_attn.dt_bias', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0589 // fingerprint=7a97290a35883963c4baffd19126270a05afce676bd04a6dbd8fdb0f39e52586
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.34.linear_attn.norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0590 // fingerprint=afefafa3fa9f370dd0fc1f5017d1d948fd57269ee6d2fe6fd253e1b08d7a1a2d
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.34.linear_attn.out_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.34.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0591 // fingerprint=8492cb52d28bd6f1c6179117a4b8a26766f583a473e61c8b58c174c16fe73520
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.34.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0592 // fingerprint=bb8b3740a4c92584d0901ab72df1b20a98ca40d20435344cd3321ea494155dcd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1667'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0593 // fingerprint=4dc1d2d25cccb7e4fa0b0863521f3ef4c99640adc17d32fb69269bbefe386520
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.34.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0594 // fingerprint=68e218bda26f75addff0aac2c4c874e20064e928a8a9427d57bcd6a1cbb40dc7
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1670'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0595 // fingerprint=89c2fec833316dc37d676cd9fa3b0cfd4c38cec525bfda8dfd862c30b738d63a
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.34.linear_attn.in_proj_qkv.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.34.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.34.linear_attn.in_proj_z.weight', Source: 'model-00010-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.34.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.34.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0596 // fingerprint=713729aca9f365441bd1601eda713492cf48408f89fd80d41301013163d9db48
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.34.linear_attn.in_proj_b.weight', Source: 'model-00010-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.34.linear_attn.in_proj_a.weight', Source: 'model-00010-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.34.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0597 // fingerprint=2c26c96a298ee42fec4d0b402d03962b3eeeeb5c0dee48b64254123e7e9d6094
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1666'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.34.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1668'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.34.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.34.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0598 // fingerprint=9cabfb5a8470bb0fb8b652353c725d2c7b487d468bd2189423b12aa35a65613a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1669'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.34.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1671'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.34.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.34.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0599 // fingerprint=dd6bfe173e52deee26c04e200640bbe29563df10dbe5ac563d207eaaa83117ea
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.34.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0600 // fingerprint=efc1ca3566ca6a2c69ffe2216b5eb3e1bcd6eb831000a45531a00755008fac22
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.34.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.34.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.34.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.34.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.34.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0601 // fingerprint=c797eefeba000d7ec2d75feaf0275879e004d78bc8f4026557209c693ddd1c31
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.34.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.34.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0602 // fingerprint=6d669cdef67f032ac5121a2cbe7027e30910633bb8f7749ea7336b2e6e550bd0
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.34.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0603 // fingerprint=170a83a90385ddaf7be98b14000cf1650a00fb055a3e0048caff2e043fad4608
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.35.self_attn.q_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0604 // fingerprint=f8d19b772aa8edb1c72c6c29cd7af33d8288ebf3789e30af1772823a05de3387
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.35.self_attn.k_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0605 // fingerprint=ee384f1c9dec5f71f0971f2531a7c20e8fdf5dd327514cbae09700952a0944a9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.35.self_attn.o_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.35.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0606 // fingerprint=adff999f1abf44cc9193075731785eacb3aff5f1d551ea192fa18e51d3cc6371
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.35.self_attn.indexer.index_qk_proj.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0607 // fingerprint=9cdc7263b1c7ba0ca63856fa7f19c5fc075ab6f33c34b2dbc08e3e310705b5df
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.35.self_attn.indexer.q_layernorm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0608 // fingerprint=a6089da9d063c681842b689c14cf5c0da38dbbb9f2850bbc66c895711ba6e3b6
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.35.self_attn.indexer.k_layernorm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0609 // fingerprint=b3a0b389c1af7dc615b2d8917e66ddfd29f8acaed25861ffe5e17511292cf74d
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.35.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0610 // fingerprint=b343ce69b734c0acc3bedd51c1291a122aef93605fa6352c23783a7e3f12a5fd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1709'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0611 // fingerprint=14a89fd4305e7773884c72757aac287c15e97fce14628c2bfcf79de4ef654f82
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.35.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0612 // fingerprint=f407c7d5484118d14a31ec5c1e2483c5c1cb5e403c620b27fee00af9f07888f8
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1712'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0613 // fingerprint=8d05ec161ae4c66f9e91a6339958c459d780f43cce1c4946ccda3857408f6442
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.35.self_attn.q_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.35.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1714'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1715'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1716'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1717'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1718'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.35.self_attn.k_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.35.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.35.self_attn.v_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.35.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.35.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0614 // fingerprint=f5200b26a3242bcf0308dcc25abfa17f0b811f97edbce83819dc73bf4955543c
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1708'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.35.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1710'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.35.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.35.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0615 // fingerprint=891d81188924ff710b1a7e31bc02059eb33776a06e952da7b6817ba68e55f190
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1711'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.35.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1713'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.35.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.35.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0616 // fingerprint=a880444dacc6e5280388596cb1066cc0a0b0f9196a2497bda444c18f50c09506
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.35.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0617 // fingerprint=8a8896afa470defc8e61f34755a96e35461b1b1513a8b9412e50c610420e5abd
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.35.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.35.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.35.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.35.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.35.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0618 // fingerprint=49f317933c3956c56139c07a78f11acd0a3c2084b9e39465464882a67d982ac5
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.35.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.35.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0619 // fingerprint=7ad294d68018609340d6409ec0afc6a800e645298cf653d36f0e1e2274712679
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.35.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0620 // fingerprint=14016868615e35624b47d891ef6acd4664f587385c2c78f23664702fdb715432
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.36.linear_attn.conv1d.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0621 // fingerprint=2cfe38a8632f40a6b23c2331cba8ae806262726d7f4289e1d5bcd1fefcdc5f0d
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.36.linear_attn.A_log', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0622 // fingerprint=f55b21ecab5475b122716b09e531482bac3c02352d904e963efe9a1cf65acda6
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.36.linear_attn.dt_bias', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0623 // fingerprint=49c9aac4f9d1398a9d1de3ee1334a5f7144974126e64cf13b2d97763a4253788
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.36.linear_attn.norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0624 // fingerprint=e1f6c193ef838f198c9319fa56793f7a3307c63c1c1d59509c4273738aabb331
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.36.linear_attn.out_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.36.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0625 // fingerprint=574131fb854a689bb0e6db36c8d9bf835c75c14ff3ed9a31e564679832931c6c
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.36.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0626 // fingerprint=38329c6022061e70a80c6c7d675e8ac73b68e8c34a34ea599315313ddf74f57f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1755'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0627 // fingerprint=ef4937b994d5aa162fc321bb7d623b2b20689fc5342fe42da7e16f1460cba8b0
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.36.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0628 // fingerprint=b1794623065332182d3d9fa96d4f07a948dc94c05896c7b096b900c43c6d9bc7
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1758'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0629 // fingerprint=37bdfa14301f828e0262019588cf939b496f2aab000859ea41bbce18c77a712a
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.36.linear_attn.in_proj_qkv.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.36.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.36.linear_attn.in_proj_z.weight', Source: 'model-00010-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.36.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.36.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0630 // fingerprint=8b2592204be89e4098d35fade4e8a8aadcd1b5d400a30daae6b9c1afaaaf7682
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.36.linear_attn.in_proj_b.weight', Source: 'model-00010-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.36.linear_attn.in_proj_a.weight', Source: 'model-00010-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.36.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0631 // fingerprint=bbea331a7d693145c1bc2e55ebaceae4fc79d03375f0041752f3e93b4b03328c
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1754'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.36.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1756'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.36.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.36.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0632 // fingerprint=991dd016259f79db030db13f861982ce481d7f07d690a2bc60916a8e02582c8f
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1757'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.36.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1759'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.36.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.36.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0633 // fingerprint=8bf839c805543045521d388be1fdb23b88815ea39efd794db0978a58b6acf688
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.36.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0634 // fingerprint=69425ffb38ef313ec8d21a3bbdb1a9c598497a685dc27e8f7489ae0c067f4a3c
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.36.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.36.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.36.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.36.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.36.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0635 // fingerprint=269aae2f3921c587b3d4a3e264c53d06cb48607737896bc5717ba9e1336f90b5
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.36.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.36.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0636 // fingerprint=13f266e4c42dab0d988a49cfb1f2066a11c6eb46eb28488ef797154921ac5a32
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.36.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0637 // fingerprint=e53eb645dbfda1f24e7a3c233b14b0e8b53d33bf0effaa48a18c20d3c3acd625
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.37.linear_attn.conv1d.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0638 // fingerprint=8e54b2c205c576a840e4178561663f56b3a03bd2ac78e51c57c6389dc17240ba
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.37.linear_attn.A_log', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0639 // fingerprint=40043022893f10e375e2635ce15f6592fc1faac1843bb2dbf8c4543471d5a38b
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.37.linear_attn.dt_bias', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0640 // fingerprint=711e194e0fdefe765ffb957a95f59044b00bbacfacf2263014519fe156ac181f
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.37.linear_attn.norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0641 // fingerprint=bd56e0fbf26944d41d0b79dc2c8c681dd88dc8ccc46f97f1bee98dfa461a95e0
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.37.linear_attn.out_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.37.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0642 // fingerprint=6ae4927ec6276cab5c1aa098326d5812c8a4f7d6a21b7b02a76eb88fd4229d58
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.37.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0643 // fingerprint=4ba7c6db0df3a8782f419d6ad882455e694a4a97d490060b9b88dbf1dffcc555
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1796'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0644 // fingerprint=918639b67ef7bce4e012548a4b3099a285d3199b462b4931e1f401227c3f2690
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.37.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0645 // fingerprint=977639bfb12ebcca7d888496681cb22a34f9ca65dbf335e1d76a98ced07da027
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1799'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0646 // fingerprint=366cb656908c25b87d2e0ea4ffa1e26e9bbed4e9fd992dc01ae142ffc5eb49d7
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.37.linear_attn.in_proj_qkv.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.37.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.37.linear_attn.in_proj_z.weight', Source: 'model-00010-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.37.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.37.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0647 // fingerprint=2dced5a5ee3e4cff8468cc9676383e9c0e0bce21053b3d211fdf8a700b5e9de7
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.37.linear_attn.in_proj_b.weight', Source: 'model-00010-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.37.linear_attn.in_proj_a.weight', Source: 'model-00010-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.37.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0648 // fingerprint=a822896350b92124081555b348740297a3c8a4fce28c423e3256b3e9607f56e1
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1795'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.37.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1797'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.37.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.37.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0649 // fingerprint=4e44f3dc91d05c9db817f92e19ea79575db5e482f09def174be6ff480da6676e
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1798'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.37.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1800'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.37.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.37.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0650 // fingerprint=6f0db97a558ed39fa3508995a5aaa16855e0d9b245e43469059b672df3c8086a
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.37.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0651 // fingerprint=fedad96abee83c2d0666f860b4808e659f383ae0666f9cb406c5b2ff0ef1c2be
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.37.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.37.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.37.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.37.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.37.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0652 // fingerprint=dfcfba2f756d498dc03bbd8d071d6c2c22b129e70c946ed4bfd49374133be49a
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.37.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.37.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0653 // fingerprint=05af7b50743f8863c6e2c6c02bf92b1c2dc9b624f2a8e4c93e4cf9513e775637
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.37.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0654 // fingerprint=03f63b5297b039ba40fdcbe39f1222bf034bedc1ae44a58173a15da4343ad928
    {
      yield (WeightRef(bf16[8192,1,4], 'model.language_model.layers.38.linear_attn.conv1d.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0655 // fingerprint=ec2af3c49b0c99ff0c3608c7efc31433b3186e0927d53b7246455e5743a97bf3
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.38.linear_attn.A_log', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0656 // fingerprint=8fbed3376cf4c8cd8506c784a5fc3572817775f193241ea9b1bfc825a5da4a46
    {
      yield (WeightRef(bf16[32], 'model.language_model.layers.38.linear_attn.dt_bias', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0657 // fingerprint=9e0b99f8b999da455692331433c4a02d80920387e048dc786c23556c217fd87c
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.38.linear_attn.norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0658 // fingerprint=fbb969ef9d4761be7d052499dda021d06070e20cb8919b504e583d61bf0a3e44
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.38.linear_attn.out_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.38.linear_attn.out_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0659 // fingerprint=1f0a93a5a50b7cc1a2ecbf8d1b4606a53a69497eed838ffdb19adaa026833194
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.38.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0660 // fingerprint=13310a5a077271728899ee7c21b29df6d7c78f21f7b9e2cd10b99b2c10035bcf
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1837'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0661 // fingerprint=517dd128cf83e8d3993561e54159ec0b2aaeb06773b33de8010956b42e1f9cbc
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.38.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0662 // fingerprint=5849983a4ed64ff025858f839a8def11f51ae0145dbfa45c837709b314e40ff3
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1840'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0663 // fingerprint=c8c5ae3f4d1a19aeebd2d760d9b3a83c86a895dfc8951c358aec2c69fa59181b
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.38.linear_attn.in_proj_qkv.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.38.linear_attn.in_proj_qkv.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[4096,2048], 'model.language_model.layers.38.linear_attn.in_proj_z.weight', Source: 'model-00010-of-00011.safetensors')): // U8[4096,1680] name='model.language_model.layers.38.linear_attn.in_proj_z.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[12288,1680] name='model.language_model.layers.38.linear_attn.in_proj_qkvz.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0664 // fingerprint=fb7c4d4547d8f8d1ef054c65f3a2d4d1a0844bc10aafc48ef36d3d5a99f9966e
    {
      %0 = Tensors.Concat(Axis: 0, WeightRef(bf16[32,2048], 'model.language_model.layers.38.linear_attn.in_proj_b.weight', Source: 'model-00010-of-00011.safetensors'), WeightRef(bf16[32,2048], 'model.language_model.layers.38.linear_attn.in_proj_a.weight', Source: 'model-00010-of-00011.safetensors')): // bf16[64,2048] name='model.language_model.layers.38.linear_attn.in_proj_ba.weight'
      yield (%0)
    }
    constant_recipe constant_recipe_0665 // fingerprint=b17b1ea075689da7609a44ca24f59e69ec60ba0828ca76a1dfb3baaa24da0395
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1836'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.38.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1838'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.38.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.38.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0666 // fingerprint=4493b2d6aedf82bd3925f38c42e8be1a9299cfce7e0ccbd3ec24216f27e27a6b
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1839'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.38.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1841'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.38.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.38.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0667 // fingerprint=4f62ba31aa3b72f72b678526f7c6c82d3d4585e003b53cb6b787023fda6da0f7
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.38.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0668 // fingerprint=4a75f9b2127521979e0d7e5b44b48e9a96ef1fca49c0e09b1dc718eeccd96273
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.38.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.38.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.38.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.38.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.38.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0669 // fingerprint=a1c0d80a3d9478472d15b1a9cbb8a3ea4be9b82160fa1d85c6337681608d5442
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.38.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.38.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0670 // fingerprint=a86b2bd77d57a3efe292d7349f3492f58e4e3aba88e28e4611cf448ba437798a
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.38.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0671 // fingerprint=8961ccabda25f0d28cd79f3c0806d7293eed9b5066395c8d030e71a4f2500585
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.39.self_attn.q_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0672 // fingerprint=08e254c423fdf54e18dd11cb1748fbf76edca154ef6abc583b9b5f829370b328
    {
      yield (WeightRef(bf16[256], 'model.language_model.layers.39.self_attn.k_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0673 // fingerprint=c97585b67e3eb8816057a09cadecd440bd3939f7dded3f47c1d2949135a426ec
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,4096], 'model.language_model.layers.39.self_attn.o_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,3360] name='model.language_model.layers.39.self_attn.o_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0674 // fingerprint=25b2b2ce65d1d44739b9a8f5a4e19573b7735a6d591a3b801cbc866b573ebc73
    {
      yield (WeightRef(bf16[640,2048], 'model.language_model.layers.39.self_attn.indexer.index_qk_proj.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0675 // fingerprint=bf2c54c0165c5159496e765b35fd87b8ea518eee1b11cb3d10250dfe1289f2f9
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.39.self_attn.indexer.q_layernorm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0676 // fingerprint=b7bc7146f953da58ebedae7a54e7b2acbba6d03abc02b6d0b4f57690d5e86bec
    {
      yield (WeightRef(bf16[128], 'model.language_model.layers.39.self_attn.indexer.k_layernorm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0677 // fingerprint=c6aa6d43084df0d950966c0d903d0b561a94fbf233ebbebbfded51cc2ae71c1e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.39.attn_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0678 // fingerprint=2c104c70524ffd691af77a8f51a291236238c00110cb08e8f9efaa4907310d08
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1879'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0679 // fingerprint=c2335e817de2b77d2cfc6ec778199fcaf258b5aa04181e346213ec364d004e3f
    {
      yield (WeightRef(bf16[8192], 'model.language_model.layers.39.mlp_hyper_connection.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0680 // fingerprint=31f20d0972b67f20540d1f0ac089e07cf7fca7415bfe636f394cd1559fe87405
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1882'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0681 // fingerprint=11218c93420bba20c3e70a8d4fbe5b0d465dcd2dcdc2e6c39a2752e0e24103e9
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[8192,2048], 'model.language_model.layers.39.self_attn.q_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[8192,1680] name='model.language_model.layers.39.self_attn.q_proj.weight.q6_k'
      %1 = Tensors.Reshape(Shape: [16, 2, 256, 1680], %0): // U8[16,2,256,1680] name='n1884'
      %2 = Tensors.Slice(Axes: [1], Ends: [1], Starts: [0], Steps: [1], %1): // U8[16,1,256,1680] name='n1885'
      %3 = Tensors.Reshape(Shape: [4096, 1680], %2): // U8[4096,1680] name='n1886'
      %4 = Tensors.Slice(Axes: [1], Ends: [2], Starts: [1], Steps: [1], %1): // U8[16,1,256,1680] name='n1887'
      %5 = Tensors.Reshape(Shape: [4096, 1680], %4): // U8[4096,1680] name='n1888'
      %6 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.39.self_attn.k_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.39.self_attn.k_proj.weight.q6_k'
      %7 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.39.self_attn.v_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.39.self_attn.v_proj.weight.q6_k'
      %8 = Tensors.Concat(Axis: 0, %3, %5, %6, %7): // U8[9216,1680] name='model.language_model.layers.39.self_attn.qkv_proj.weight.q6_k'
      yield (%8)
    }
    constant_recipe constant_recipe_0682 // fingerprint=a537abdfe1da63954e79d1487d1ba96a929c28044229010553b1a26392ba56bd
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1878'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.39.attn_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1880'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.39.attn_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.39.attn_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0683 // fingerprint=6952921c8fce0023ca92a0a81ce86cd87220c7c628b459d0ca660543b7299131
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1881'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down.weight.codes'
      %2 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[4,8192], 'model.language_model.layers.39.mlp_hyper_connection.block_inject_weight.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[4,8192], f16[4,256]) name='n1883'
      %3 = GetItem(%2, 0): // U8[4,8192] name='model.language_model.layers.39.mlp_hyper_connection.block_inject_weight.weight.codes'
      %4 = Tensors.Concat(Axis: 0, %1, %3): // U8[260,8192] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'
      %5 = GetItem(%0, 1): // f16[256,256] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down.weight.scales'
      %6 = GetItem(%2, 1): // f16[4,256] name='model.language_model.layers.39.mlp_hyper_connection.block_inject_weight.weight.scales'
      %7 = Tensors.Concat(Axis: 0, %5, %6): // f16[260,256] name='model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales'
      yield (%4, %7)
    }
    constant_recipe constant_recipe_0685 // fingerprint=d36eadebac6150325b81a81bc5b6e67395ae9e8e0d8ff7d9678094d254646620
    {
      yield (WeightRef(bf16[1,2048], 'model.language_model.layers.39.mlp.shared_expert_gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0686 // fingerprint=3ed837ea5f92b08998c345bc19c017354a6c5f7f0284982aed535b1a495a1a93
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.39.mlp.shared_expert.gate_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.39.mlp.shared_expert.gate_proj.weight.q6_k'
      %1 = NN.PackQ6KWeight(WeightRef(bf16[512,2048], 'model.language_model.layers.39.mlp.shared_expert.up_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[512,1680] name='model.language_model.layers.39.mlp.shared_expert.up_proj.weight.q6_k'
      %2 = Tensors.Concat(Axis: 0, %0, %1): // U8[1024,1680] name='model.language_model.layers.39.mlp.shared_expert.gate_up_proj.weight.q6_k'
      yield (%2)
    }
    constant_recipe constant_recipe_0687 // fingerprint=3bfdbacbad5433ed40afb01a4583ef974a4befef96967f5b123695ad02c58e76
    {
      %0 = NN.PackQ6KWeight(WeightRef(bf16[2048,512], 'model.language_model.layers.39.mlp.shared_expert.down_proj.weight', Source: 'model-00010-of-00011.safetensors')): // U8[2048,420] name='model.language_model.layers.39.mlp.shared_expert.down_proj.weight.q6_k'
      yield (%0)
    }
    constant_recipe constant_recipe_0688 // fingerprint=8dfde1de929eb03521053ee2630188fefcdb3a1499be2442999a21e622f6ed63
    {
      yield (WeightRef(bf16[256,2048], 'model.language_model.layers.39.mlp.gate.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0689 // fingerprint=dd2ea117ea97f905654cce3ec73796984aadf465f0ff02196e825c3db47b866e
    {
      yield (WeightRef(bf16[8192], 'model.language_model.hyper_connection_mixer.hc_norm.weight', Source: 'model-00010-of-00011.safetensors'))
    }
    constant_recipe constant_recipe_0690 // fingerprint=c9ee73d39c40696e8dd749d68216d9cbaab2ff247a1dd58309c04f63cfdac20a
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[256,8192], 'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[256,8192], f16[256,256]) name='n1924'
      %1 = GetItem(%0, 0): // U8[256,8192] name='model.language_model.hyper_connection_mixer.input_mix_weight_down.weight.codes'
      %2 = GetItem(%0, 1): // f16[256,256] name='model.language_model.hyper_connection_mixer.input_mix_weight_down.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0691 // fingerprint=83bef4d639f49e6cbbe49af2a9f8ee6bf7be61fe34dc5df34053f12dd33a6e69
    {
      %0 = NN.PackInt8Weight(BlockK: 32, Rounding: 'hc8', ScaleDtype: 'float16', WeightRef(bf16[8192,256], 'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[8192,256], f16[8192,8]) name='n1925'
      %1 = GetItem(%0, 0): // U8[8192,256] name='model.language_model.hyper_connection_mixer.input_mix_weight_up.weight.codes'
      %2 = GetItem(%0, 1): // f16[8192,8] name='model.language_model.hyper_connection_mixer.input_mix_weight_up.weight.scales'
      yield (%1, %2)
    }
    constant_recipe constant_recipe_0692 // fingerprint=a670bf303ea9e7616880ed4d0a3aaf5f3936819c7dba6e0201785b7c7e02c8ec
    {
      %0 = NN.PackInt8Weight(BitPlanes: True, BlockK: 32, Rounding: 'ggml_q8_0', ScaleDtype: 'float16', WeightRef(bf16[248320,2048], 'lm_head.weight', Source: 'model-00010-of-00011.safetensors')): // (U8[248320,2048], f16[248320,64]) name='n1947'
      %1 = GetItem(%0, 0): // U8[248320,2048] name='lm_head.weight.codes'
      %2 = GetItem(%0, 1): // f16[248320,64] name='lm_head.weight.scales'
      yield (%1, %2)
    }
    %w0 = None(): // none name='n12.none'
  }
  // compute
  %0   = NN.RotaryEmbedding(AttentionScaling: 1.0, HeadDim: 64, Theta: 10000000.0, %token_embedding_row, %paged_state): // (f32[1,1,64], f32[1,1,64]) !read<paged_attention_kv_cache> name='position_embeddings'
  %1   = Tensors.Reshape(Shape: [1, 1, 2048], %token_embedding_row): // bf16[1,1,2048] name='n0'
  %2   = Tensors.BroadcastTo(OutputDtype: 'float32', Shape: [1, 4, 2048], %1): // f32[1,4,2048] name='n1'
  %3   = Tensors.Reshape(Shape: [1, 8192], %2): // f32[1,8192] name='initial_streams'
  %4   = Call(Callee: 'decode_linear', %3, %gdn_state, const(i32[] : 0), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0002', Output: 'w_model_language_model_layers_0_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0003', Output: 'w_model_language_model_layers_0_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0004', Output: 'w_model_language_model_layers_0_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0005', Output: 'w_model_language_model_layers_0_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0006', Output: 'model.language_model.layers.0.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0007', Output: 'w_model_language_model_layers_0_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0008', Output: 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0008', Output: 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0009', Output: 'w_model_language_model_layers_0_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0010', Output: 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0010', Output: 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0011', Output: 'model.language_model.layers.0.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0012', Output: 'model.language_model.layers.0.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0013', Output: 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0013', Output: 'model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0014', Output: 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0014', Output: 'model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_0_call'
  %5   = nn.fp32_router_logits(%ple_rows_1, ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0015', Output: 'w_model_language_model_layers_1_ple_key_proj_weight')): // f32[1,8192] name='n218'
  %6   = Tensors.Reshape(Shape: [1, 4, 2048], %5): // f32[1,4,2048] name='n219'
  %7   = GetItem(%4, 0): // f32[1,8192] name='layer_0_0'
  %8   = GetItem(%4, 1): // f32[1,2048] name='layer_0_1'
  %9   = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %8, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0017', Output: 'model.language_model.layers.0.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_0_shared_gate_up'
  %10  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %9, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0019', Output: 'model.language_model.layers.0.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n187'
  %11  = nn.fp32_router_logits(%8, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0021', Output: 'w_model_language_model_layers_0_mlp_gate_weight')): // f32[1,256] name='n189'
  %12  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %11, %w0): // (f32[1,8], i32[1,8]) name='n191'
  %13  = GetItem(%12, 1): // i32[1,8] name='n193'
  %14  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 0, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %13): // U8[14188544] name='n197'
  %15  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 0, Preactivated: True, %resident_base, %14, %layer_desc, %expert_offsets, %13, %8): // f32[1,8,512] name='n199'
  %16  = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 0, %resident_base, %14, %layer_desc, %expert_offsets, %13, %15): // f32[8,2048] name='n200'
  %17  = GetItem(%4, 2): // f32[1,4] name='layer_0_2'
  %18  = GetItem(%12, 0): // f32[1,8] name='n196'
  %19  = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %7, %8, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0016', Output: 'w_model_language_model_layers_0_mlp_shared_expert_gate_weight'), %10, %16, %17, %18): // f32[1,8192] name='n217'
  %20  = Tensors.Reshape(Shape: [1, 4, 2048], %19): // f32[1,4,2048] name='n229'
  %21  = NN.PLEGroupedGate(DotScale: 0.02209708691207961, KeyEpsilon: 1e-06, QueryEpsilon: 1e-06, %6, %20, ConstAssetRef(f32[1,4,2048], Recipe: 'constant_recipe_0022', Output: 'n227'), ConstAssetRef(f32[1,4,2048], Recipe: 'constant_recipe_0022', Output: 'n237')): // f32[1,4] name='n245'
  %22  = nn.fp32_router_logits(%ple_rows_1, ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0023', Output: 'w_model_language_model_layers_1_ple_value_proj_weight')): // f32[1,2048] name='layer_1_ple_value'
  %23  = NN.PLEGatedNorm(Epsilon: 1e-06, %21, %22, ConstAssetRef(f32[1,4,2048], Recipe: 'constant_recipe_0022', Output: 'n260')): // (f32[1,8192], f32[1,8192]) name='n262.ple_gated_norm'
  %24  = GetItem(%23, 1): // f32[1,8192] name='n262'
  %25  = GetItem(%23, 0): // f32[1,8192] name='n251'
  %26  = NN.PLEShortConv(Dilation: 3, %24, %ple_history_1, ConstAssetRef(f32[8192,1,4], Recipe: 'constant_recipe_0024', Output: 'n263'), %25, %19): // (f32[1,8192], f32[9,8192]) name='layer_1_ple_short_conv'
  %27  = GetItem(%26, 0): // f32[1,8192] name='layer_1_ple_injected'
  %28  = GetItem(%4, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_0_3'
  %29  = Call(Callee: 'decode_linear', %27, %28, const(i32[] : 1), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0025', Output: 'w_model_language_model_layers_1_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0026', Output: 'w_model_language_model_layers_1_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0027', Output: 'w_model_language_model_layers_1_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0028', Output: 'w_model_language_model_layers_1_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0029', Output: 'model.language_model.layers.1.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0030', Output: 'w_model_language_model_layers_1_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0031', Output: 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0031', Output: 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0032', Output: 'w_model_language_model_layers_1_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0033', Output: 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0033', Output: 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0034', Output: 'model.language_model.layers.1.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0035', Output: 'model.language_model.layers.1.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0036', Output: 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0036', Output: 'model.language_model.layers.1.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0037', Output: 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0037', Output: 'model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_1_call'
  %30  = GetItem(%29, 0): // f32[1,8192] name='layer_1_0'
  %31  = GetItem(%29, 1): // f32[1,2048] name='layer_1_1'
  %32  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %31, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0039', Output: 'model.language_model.layers.1.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_1_shared_gate_up'
  %33  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %32, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0040', Output: 'model.language_model.layers.1.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n275'
  %34  = nn.fp32_router_logits(%31, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0041', Output: 'w_model_language_model_layers_1_mlp_gate_weight')): // f32[1,256] name='n277'
  %35  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %34, %w0): // (f32[1,8], i32[1,8]) name='n279'
  %36  = GetItem(%35, 1): // i32[1,8] name='n281'
  %37  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 1, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %36): // U8[14188544] name='n285'
  %38  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 1, Preactivated: True, %resident_base, %37, %layer_desc, %expert_offsets, %36, %31): // f32[1,8,512] name='n287'
  %39  = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 1, %resident_base, %37, %layer_desc, %expert_offsets, %36, %38): // f32[8,2048] name='n288'
  %40  = GetItem(%29, 2): // f32[1,4] name='layer_1_2'
  %41  = GetItem(%35, 0): // f32[1,8] name='n284'
  %42  = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %30, %31, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0038', Output: 'w_model_language_model_layers_1_mlp_shared_expert_gate_weight'), %33, %39, %40, %41): // f32[1,8192] name='n305'
  %43  = GetItem(%29, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_1_3'
  %44  = Call(Callee: 'decode_linear', %42, %43, const(i32[] : 2), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0042', Output: 'w_model_language_model_layers_2_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0043', Output: 'w_model_language_model_layers_2_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0044', Output: 'w_model_language_model_layers_2_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0045', Output: 'w_model_language_model_layers_2_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0046', Output: 'model.language_model.layers.2.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0047', Output: 'w_model_language_model_layers_2_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0048', Output: 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0048', Output: 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0049', Output: 'w_model_language_model_layers_2_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0050', Output: 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0050', Output: 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0051', Output: 'model.language_model.layers.2.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0052', Output: 'model.language_model.layers.2.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0053', Output: 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0053', Output: 'model.language_model.layers.2.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0054', Output: 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0054', Output: 'model.language_model.layers.2.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_2_call'
  %45  = GetItem(%44, 0): // f32[1,8192] name='layer_2_0'
  %46  = GetItem(%44, 1): // f32[1,2048] name='layer_2_1'
  %47  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %46, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0056', Output: 'model.language_model.layers.2.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_2_shared_gate_up'
  %48  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %47, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0057', Output: 'model.language_model.layers.2.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n316'
  %49  = nn.fp32_router_logits(%46, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0058', Output: 'w_model_language_model_layers_2_mlp_gate_weight')): // f32[1,256] name='n318'
  %50  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %49, %w0): // (f32[1,8], i32[1,8]) name='n320'
  %51  = GetItem(%50, 1): // i32[1,8] name='n322'
  %52  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 2, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %51): // U8[14188544] name='n326'
  %53  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 2, Preactivated: True, %resident_base, %52, %layer_desc, %expert_offsets, %51, %46): // f32[1,8,512] name='n328'
  %54  = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 2, %resident_base, %52, %layer_desc, %expert_offsets, %51, %53): // f32[8,2048] name='n329'
  %55  = GetItem(%44, 2): // f32[1,4] name='layer_2_2'
  %56  = GetItem(%50, 0): // f32[1,8] name='n325'
  %57  = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %45, %46, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0055', Output: 'w_model_language_model_layers_2_mlp_shared_expert_gate_weight'), %48, %54, %55, %56): // f32[1,8192] name='n346'
  %58  = GetItem(%0, 0): // f32[1,1,64] name='main_rotary_0'
  %59  = GetItem(%0, 1): // f32[1,1,64] name='main_rotary_1'
  %60  = Call(Callee: 'decode_qsa', %57, %paged_state, const(i32[] : 0), %qsa_index_state, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0059', Output: 'w_model_language_model_layers_3_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0060', Output: 'w_model_language_model_layers_3_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0061', Output: 'model.language_model.layers.3.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0062', Output: 'w_model_language_model_layers_3_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0063', Output: 'w_model_language_model_layers_3_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0064', Output: 'w_model_language_model_layers_3_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0065', Output: 'w_model_language_model_layers_3_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0066', Output: 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0066', Output: 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0067', Output: 'w_model_language_model_layers_3_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0068', Output: 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0068', Output: 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0069', Output: 'model.language_model.layers.3.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0070', Output: 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0070', Output: 'model.language_model.layers.3.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0071', Output: 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0071', Output: 'model.language_model.layers.3.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_3_call'
  %61  = GetItem(%60, 0): // f32[1,8192] name='layer_3_0'
  %62  = GetItem(%60, 1): // f32[1,2048] name='layer_3_1'
  %63  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %62, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0073', Output: 'model.language_model.layers.3.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_3_shared_gate_up'
  %64  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %63, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0074', Output: 'model.language_model.layers.3.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n363'
  %65  = nn.fp32_router_logits(%62, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0075', Output: 'w_model_language_model_layers_3_mlp_gate_weight')): // f32[1,256] name='n365'
  %66  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %65, %w0): // (f32[1,8], i32[1,8]) name='n367'
  %67  = GetItem(%66, 1): // i32[1,8] name='n369'
  %68  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 3, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %67): // U8[14188544] name='n373'
  %69  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 3, Preactivated: True, %resident_base, %68, %layer_desc, %expert_offsets, %67, %62): // f32[1,8,512] name='n375'
  %70  = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 3, %resident_base, %68, %layer_desc, %expert_offsets, %67, %69): // f32[8,2048] name='n376'
  %71  = GetItem(%60, 2): // f32[1,4] name='layer_3_2'
  %72  = GetItem(%66, 0): // f32[1,8] name='n372'
  %73  = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %61, %62, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0072', Output: 'w_model_language_model_layers_3_mlp_shared_expert_gate_weight'), %64, %70, %71, %72): // f32[1,8192] name='n393'
  %74  = GetItem(%44, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_2_3'
  %75  = Call(Callee: 'decode_linear', %73, %74, const(i32[] : 3), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0076', Output: 'w_model_language_model_layers_4_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0077', Output: 'w_model_language_model_layers_4_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0078', Output: 'w_model_language_model_layers_4_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0079', Output: 'w_model_language_model_layers_4_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0080', Output: 'model.language_model.layers.4.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0081', Output: 'w_model_language_model_layers_4_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0082', Output: 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0082', Output: 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0083', Output: 'w_model_language_model_layers_4_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0084', Output: 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0084', Output: 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0085', Output: 'model.language_model.layers.4.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0086', Output: 'model.language_model.layers.4.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0087', Output: 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0087', Output: 'model.language_model.layers.4.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0088', Output: 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0088', Output: 'model.language_model.layers.4.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_4_call'
  %76  = GetItem(%75, 0): // f32[1,8192] name='layer_4_0'
  %77  = GetItem(%75, 1): // f32[1,2048] name='layer_4_1'
  %78  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %77, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0090', Output: 'model.language_model.layers.4.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_4_shared_gate_up'
  %79  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %78, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0091', Output: 'model.language_model.layers.4.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n404'
  %80  = nn.fp32_router_logits(%77, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0092', Output: 'w_model_language_model_layers_4_mlp_gate_weight')): // f32[1,256] name='n406'
  %81  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %80, %w0): // (f32[1,8], i32[1,8]) name='n408'
  %82  = GetItem(%81, 1): // i32[1,8] name='n410'
  %83  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 4, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %82): // U8[14188544] name='n414'
  %84  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 4, Preactivated: True, %resident_base, %83, %layer_desc, %expert_offsets, %82, %77): // f32[1,8,512] name='n416'
  %85  = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 4, %resident_base, %83, %layer_desc, %expert_offsets, %82, %84): // f32[8,2048] name='n417'
  %86  = GetItem(%75, 2): // f32[1,4] name='layer_4_2'
  %87  = GetItem(%81, 0): // f32[1,8] name='n413'
  %88  = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %76, %77, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0089', Output: 'w_model_language_model_layers_4_mlp_shared_expert_gate_weight'), %79, %85, %86, %87): // f32[1,8192] name='n434'
  %89  = GetItem(%75, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_4_3'
  %90  = Call(Callee: 'decode_linear', %88, %89, const(i32[] : 4), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0093', Output: 'w_model_language_model_layers_5_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0094', Output: 'w_model_language_model_layers_5_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0095', Output: 'w_model_language_model_layers_5_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0096', Output: 'w_model_language_model_layers_5_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0097', Output: 'model.language_model.layers.5.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0098', Output: 'w_model_language_model_layers_5_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0099', Output: 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0099', Output: 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0100', Output: 'w_model_language_model_layers_5_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0101', Output: 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0101', Output: 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0102', Output: 'model.language_model.layers.5.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0103', Output: 'model.language_model.layers.5.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0104', Output: 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0104', Output: 'model.language_model.layers.5.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0105', Output: 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0105', Output: 'model.language_model.layers.5.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_5_call'
  %91  = GetItem(%90, 0): // f32[1,8192] name='layer_5_0'
  %92  = GetItem(%90, 1): // f32[1,2048] name='layer_5_1'
  %93  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %92, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0107', Output: 'model.language_model.layers.5.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_5_shared_gate_up'
  %94  = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %93, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0108', Output: 'model.language_model.layers.5.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n445'
  %95  = nn.fp32_router_logits(%92, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0109', Output: 'w_model_language_model_layers_5_mlp_gate_weight')): // f32[1,256] name='n447'
  %96  = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %95, %w0): // (f32[1,8], i32[1,8]) name='n449'
  %97  = GetItem(%96, 1): // i32[1,8] name='n451'
  %98  = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 5, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %97): // U8[14188544] name='n455'
  %99  = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 5, Preactivated: True, %resident_base, %98, %layer_desc, %expert_offsets, %97, %92): // f32[1,8,512] name='n457'
  %100 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 5, %resident_base, %98, %layer_desc, %expert_offsets, %97, %99): // f32[8,2048] name='n458'
  %101 = GetItem(%90, 2): // f32[1,4] name='layer_5_2'
  %102 = GetItem(%96, 0): // f32[1,8] name='n454'
  %103 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %91, %92, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0106', Output: 'w_model_language_model_layers_5_mlp_shared_expert_gate_weight'), %94, %100, %101, %102): // f32[1,8192] name='n475'
  %104 = GetItem(%90, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_5_3'
  %105 = Call(Callee: 'decode_linear', %103, %104, const(i32[] : 5), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0110', Output: 'w_model_language_model_layers_6_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0111', Output: 'w_model_language_model_layers_6_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0112', Output: 'w_model_language_model_layers_6_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0113', Output: 'w_model_language_model_layers_6_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0114', Output: 'model.language_model.layers.6.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0115', Output: 'w_model_language_model_layers_6_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0116', Output: 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0116', Output: 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0117', Output: 'w_model_language_model_layers_6_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0118', Output: 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0118', Output: 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0119', Output: 'model.language_model.layers.6.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0120', Output: 'model.language_model.layers.6.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0121', Output: 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0121', Output: 'model.language_model.layers.6.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0122', Output: 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0122', Output: 'model.language_model.layers.6.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_6_call'
  %106 = GetItem(%105, 0): // f32[1,8192] name='layer_6_0'
  %107 = GetItem(%105, 1): // f32[1,2048] name='layer_6_1'
  %108 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %107, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0124', Output: 'model.language_model.layers.6.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_6_shared_gate_up'
  %109 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %108, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0125', Output: 'model.language_model.layers.6.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n486'
  %110 = nn.fp32_router_logits(%107, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0126', Output: 'w_model_language_model_layers_6_mlp_gate_weight')): // f32[1,256] name='n488'
  %111 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %110, %w0): // (f32[1,8], i32[1,8]) name='n490'
  %112 = GetItem(%111, 1): // i32[1,8] name='n492'
  %113 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 6, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %112): // U8[14188544] name='n496'
  %114 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 6, Preactivated: True, %resident_base, %113, %layer_desc, %expert_offsets, %112, %107): // f32[1,8,512] name='n498'
  %115 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 6, %resident_base, %113, %layer_desc, %expert_offsets, %112, %114): // f32[8,2048] name='n499'
  %116 = GetItem(%105, 2): // f32[1,4] name='layer_6_2'
  %117 = GetItem(%111, 0): // f32[1,8] name='n495'
  %118 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %106, %107, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0123', Output: 'w_model_language_model_layers_6_mlp_shared_expert_gate_weight'), %109, %115, %116, %117): // f32[1,8192] name='n516'
  %119 = GetItem(%60, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_3_3'
  %120 = GetItem(%60, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_3_4'
  %121 = Call(Callee: 'decode_qsa', %118, %119, const(i32[] : 1), %120, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0127', Output: 'w_model_language_model_layers_7_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0128', Output: 'w_model_language_model_layers_7_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0129', Output: 'model.language_model.layers.7.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0130', Output: 'w_model_language_model_layers_7_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0131', Output: 'w_model_language_model_layers_7_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0132', Output: 'w_model_language_model_layers_7_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0133', Output: 'w_model_language_model_layers_7_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0134', Output: 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0134', Output: 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0135', Output: 'w_model_language_model_layers_7_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0136', Output: 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0136', Output: 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0137', Output: 'model.language_model.layers.7.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0138', Output: 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0138', Output: 'model.language_model.layers.7.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0139', Output: 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0139', Output: 'model.language_model.layers.7.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_7_call'
  %122 = GetItem(%121, 0): // f32[1,8192] name='layer_7_0'
  %123 = GetItem(%121, 1): // f32[1,2048] name='layer_7_1'
  %124 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %123, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0141', Output: 'model.language_model.layers.7.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_7_shared_gate_up'
  %125 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %124, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0142', Output: 'model.language_model.layers.7.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n533'
  %126 = nn.fp32_router_logits(%123, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0143', Output: 'w_model_language_model_layers_7_mlp_gate_weight')): // f32[1,256] name='n535'
  %127 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %126, %w0): // (f32[1,8], i32[1,8]) name='n537'
  %128 = GetItem(%127, 1): // i32[1,8] name='n539'
  %129 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 7, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %128): // U8[14188544] name='n543'
  %130 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 7, Preactivated: True, %resident_base, %129, %layer_desc, %expert_offsets, %128, %123): // f32[1,8,512] name='n545'
  %131 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 7, %resident_base, %129, %layer_desc, %expert_offsets, %128, %130): // f32[8,2048] name='n546'
  %132 = GetItem(%121, 2): // f32[1,4] name='layer_7_2'
  %133 = GetItem(%127, 0): // f32[1,8] name='n542'
  %134 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %122, %123, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0140', Output: 'w_model_language_model_layers_7_mlp_shared_expert_gate_weight'), %125, %131, %132, %133): // f32[1,8192] name='n563'
  %135 = GetItem(%105, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_6_3'
  %136 = Call(Callee: 'decode_linear', %134, %135, const(i32[] : 6), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0144', Output: 'w_model_language_model_layers_8_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0145', Output: 'w_model_language_model_layers_8_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0146', Output: 'w_model_language_model_layers_8_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0147', Output: 'w_model_language_model_layers_8_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0148', Output: 'model.language_model.layers.8.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0149', Output: 'w_model_language_model_layers_8_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0150', Output: 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0150', Output: 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0151', Output: 'w_model_language_model_layers_8_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0152', Output: 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0152', Output: 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0153', Output: 'model.language_model.layers.8.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0154', Output: 'model.language_model.layers.8.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0155', Output: 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0155', Output: 'model.language_model.layers.8.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0156', Output: 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0156', Output: 'model.language_model.layers.8.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_8_call'
  %137 = GetItem(%136, 0): // f32[1,8192] name='layer_8_0'
  %138 = GetItem(%136, 1): // f32[1,2048] name='layer_8_1'
  %139 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %138, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0158', Output: 'model.language_model.layers.8.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_8_shared_gate_up'
  %140 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %139, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0159', Output: 'model.language_model.layers.8.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n574'
  %141 = nn.fp32_router_logits(%138, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0160', Output: 'w_model_language_model_layers_8_mlp_gate_weight')): // f32[1,256] name='n576'
  %142 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %141, %w0): // (f32[1,8], i32[1,8]) name='n578'
  %143 = GetItem(%142, 1): // i32[1,8] name='n580'
  %144 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 8, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %143): // U8[14188544] name='n584'
  %145 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 8, Preactivated: True, %resident_base, %144, %layer_desc, %expert_offsets, %143, %138): // f32[1,8,512] name='n586'
  %146 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 8, %resident_base, %144, %layer_desc, %expert_offsets, %143, %145): // f32[8,2048] name='n587'
  %147 = GetItem(%136, 2): // f32[1,4] name='layer_8_2'
  %148 = GetItem(%142, 0): // f32[1,8] name='n583'
  %149 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %137, %138, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0157', Output: 'w_model_language_model_layers_8_mlp_shared_expert_gate_weight'), %140, %146, %147, %148): // f32[1,8192] name='n604'
  %150 = GetItem(%136, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_8_3'
  %151 = Call(Callee: 'decode_linear', %149, %150, const(i32[] : 7), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0161', Output: 'w_model_language_model_layers_9_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0162', Output: 'w_model_language_model_layers_9_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0163', Output: 'w_model_language_model_layers_9_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0164', Output: 'w_model_language_model_layers_9_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0165', Output: 'model.language_model.layers.9.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0166', Output: 'w_model_language_model_layers_9_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0167', Output: 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0167', Output: 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0168', Output: 'w_model_language_model_layers_9_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0169', Output: 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0169', Output: 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0170', Output: 'model.language_model.layers.9.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0171', Output: 'model.language_model.layers.9.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0172', Output: 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0172', Output: 'model.language_model.layers.9.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0173', Output: 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0173', Output: 'model.language_model.layers.9.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_9_call'
  %152 = GetItem(%151, 0): // f32[1,8192] name='layer_9_0'
  %153 = GetItem(%151, 1): // f32[1,2048] name='layer_9_1'
  %154 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %153, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0175', Output: 'model.language_model.layers.9.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_9_shared_gate_up'
  %155 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %154, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0176', Output: 'model.language_model.layers.9.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n615'
  %156 = nn.fp32_router_logits(%153, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0177', Output: 'w_model_language_model_layers_9_mlp_gate_weight')): // f32[1,256] name='n617'
  %157 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %156, %w0): // (f32[1,8], i32[1,8]) name='n619'
  %158 = GetItem(%157, 1): // i32[1,8] name='n621'
  %159 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 9, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %158): // U8[14188544] name='n625'
  %160 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 9, Preactivated: True, %resident_base, %159, %layer_desc, %expert_offsets, %158, %153): // f32[1,8,512] name='n627'
  %161 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 9, %resident_base, %159, %layer_desc, %expert_offsets, %158, %160): // f32[8,2048] name='n628'
  %162 = GetItem(%151, 2): // f32[1,4] name='layer_9_2'
  %163 = GetItem(%157, 0): // f32[1,8] name='n624'
  %164 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %152, %153, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0174', Output: 'w_model_language_model_layers_9_mlp_shared_expert_gate_weight'), %155, %161, %162, %163): // f32[1,8192] name='n645'
  %165 = GetItem(%151, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_9_3'
  %166 = Call(Callee: 'decode_linear', %164, %165, const(i32[] : 8), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0178', Output: 'w_model_language_model_layers_10_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0179', Output: 'w_model_language_model_layers_10_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0180', Output: 'w_model_language_model_layers_10_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0181', Output: 'w_model_language_model_layers_10_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0182', Output: 'model.language_model.layers.10.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0183', Output: 'w_model_language_model_layers_10_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0184', Output: 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0184', Output: 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0185', Output: 'w_model_language_model_layers_10_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0186', Output: 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0186', Output: 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0187', Output: 'model.language_model.layers.10.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0188', Output: 'model.language_model.layers.10.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0189', Output: 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0189', Output: 'model.language_model.layers.10.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0190', Output: 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0190', Output: 'model.language_model.layers.10.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_10_call'
  %167 = GetItem(%166, 0): // f32[1,8192] name='layer_10_0'
  %168 = GetItem(%166, 1): // f32[1,2048] name='layer_10_1'
  %169 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %168, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0192', Output: 'model.language_model.layers.10.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_10_shared_gate_up'
  %170 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %169, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0193', Output: 'model.language_model.layers.10.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n656'
  %171 = nn.fp32_router_logits(%168, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0194', Output: 'w_model_language_model_layers_10_mlp_gate_weight')): // f32[1,256] name='n658'
  %172 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %171, %w0): // (f32[1,8], i32[1,8]) name='n660'
  %173 = GetItem(%172, 1): // i32[1,8] name='n662'
  %174 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 10, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %173): // U8[14188544] name='n666'
  %175 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 10, Preactivated: True, %resident_base, %174, %layer_desc, %expert_offsets, %173, %168): // f32[1,8,512] name='n668'
  %176 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 10, %resident_base, %174, %layer_desc, %expert_offsets, %173, %175): // f32[8,2048] name='n669'
  %177 = GetItem(%166, 2): // f32[1,4] name='layer_10_2'
  %178 = GetItem(%172, 0): // f32[1,8] name='n665'
  %179 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %167, %168, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0191', Output: 'w_model_language_model_layers_10_mlp_shared_expert_gate_weight'), %170, %176, %177, %178): // f32[1,8192] name='n686'
  %180 = GetItem(%121, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_7_3'
  %181 = GetItem(%121, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_7_4'
  %182 = Call(Callee: 'decode_qsa', %179, %180, const(i32[] : 2), %181, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0195', Output: 'w_model_language_model_layers_11_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0196', Output: 'w_model_language_model_layers_11_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0197', Output: 'model.language_model.layers.11.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0198', Output: 'w_model_language_model_layers_11_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0199', Output: 'w_model_language_model_layers_11_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0200', Output: 'w_model_language_model_layers_11_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0201', Output: 'w_model_language_model_layers_11_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0202', Output: 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0202', Output: 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0203', Output: 'w_model_language_model_layers_11_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0204', Output: 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0204', Output: 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0205', Output: 'model.language_model.layers.11.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0206', Output: 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0206', Output: 'model.language_model.layers.11.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0207', Output: 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0207', Output: 'model.language_model.layers.11.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_11_call'
  %183 = GetItem(%182, 0): // f32[1,8192] name='layer_11_0'
  %184 = GetItem(%182, 1): // f32[1,2048] name='layer_11_1'
  %185 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %184, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0209', Output: 'model.language_model.layers.11.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_11_shared_gate_up'
  %186 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %185, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0210', Output: 'model.language_model.layers.11.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n703'
  %187 = nn.fp32_router_logits(%184, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0211', Output: 'w_model_language_model_layers_11_mlp_gate_weight')): // f32[1,256] name='n705'
  %188 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %187, %w0): // (f32[1,8], i32[1,8]) name='n707'
  %189 = GetItem(%188, 1): // i32[1,8] name='n709'
  %190 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 11, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %189): // U8[14188544] name='n713'
  %191 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 11, Preactivated: True, %resident_base, %190, %layer_desc, %expert_offsets, %189, %184): // f32[1,8,512] name='n715'
  %192 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 11, %resident_base, %190, %layer_desc, %expert_offsets, %189, %191): // f32[8,2048] name='n716'
  %193 = GetItem(%182, 2): // f32[1,4] name='layer_11_2'
  %194 = GetItem(%188, 0): // f32[1,8] name='n712'
  %195 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %183, %184, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0208', Output: 'w_model_language_model_layers_11_mlp_shared_expert_gate_weight'), %186, %192, %193, %194): // f32[1,8192] name='n733'
  %196 = GetItem(%166, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_10_3'
  %197 = Call(Callee: 'decode_linear', %195, %196, const(i32[] : 9), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0212', Output: 'w_model_language_model_layers_12_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0213', Output: 'w_model_language_model_layers_12_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0214', Output: 'w_model_language_model_layers_12_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0215', Output: 'w_model_language_model_layers_12_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0216', Output: 'model.language_model.layers.12.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0217', Output: 'w_model_language_model_layers_12_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0218', Output: 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0218', Output: 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0219', Output: 'w_model_language_model_layers_12_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0220', Output: 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0220', Output: 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0221', Output: 'model.language_model.layers.12.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0222', Output: 'model.language_model.layers.12.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0223', Output: 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0223', Output: 'model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0224', Output: 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0224', Output: 'model.language_model.layers.12.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_12_call'
  %198 = GetItem(%197, 0): // f32[1,8192] name='layer_12_0'
  %199 = GetItem(%197, 1): // f32[1,2048] name='layer_12_1'
  %200 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %199, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0226', Output: 'model.language_model.layers.12.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_12_shared_gate_up'
  %201 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %200, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0227', Output: 'model.language_model.layers.12.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n744'
  %202 = nn.fp32_router_logits(%199, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0228', Output: 'w_model_language_model_layers_12_mlp_gate_weight')): // f32[1,256] name='n746'
  %203 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %202, %w0): // (f32[1,8], i32[1,8]) name='n748'
  %204 = GetItem(%203, 1): // i32[1,8] name='n750'
  %205 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 12, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %204): // U8[14188544] name='n754'
  %206 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 12, Preactivated: True, %resident_base, %205, %layer_desc, %expert_offsets, %204, %199): // f32[1,8,512] name='n756'
  %207 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 12, %resident_base, %205, %layer_desc, %expert_offsets, %204, %206): // f32[8,2048] name='n757'
  %208 = GetItem(%197, 2): // f32[1,4] name='layer_12_2'
  %209 = GetItem(%203, 0): // f32[1,8] name='n753'
  %210 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %198, %199, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0225', Output: 'w_model_language_model_layers_12_mlp_shared_expert_gate_weight'), %201, %207, %208, %209): // f32[1,8192] name='n774'
  %211 = GetItem(%197, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_12_3'
  %212 = Call(Callee: 'decode_linear', %210, %211, const(i32[] : 10), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0229', Output: 'w_model_language_model_layers_13_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0230', Output: 'w_model_language_model_layers_13_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0231', Output: 'w_model_language_model_layers_13_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0232', Output: 'w_model_language_model_layers_13_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0233', Output: 'model.language_model.layers.13.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0234', Output: 'w_model_language_model_layers_13_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0235', Output: 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0235', Output: 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0236', Output: 'w_model_language_model_layers_13_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0237', Output: 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0237', Output: 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0238', Output: 'model.language_model.layers.13.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0239', Output: 'model.language_model.layers.13.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0240', Output: 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0240', Output: 'model.language_model.layers.13.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0241', Output: 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0241', Output: 'model.language_model.layers.13.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_13_call'
  %213 = GetItem(%212, 0): // f32[1,8192] name='layer_13_0'
  %214 = GetItem(%212, 1): // f32[1,2048] name='layer_13_1'
  %215 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %214, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0243', Output: 'model.language_model.layers.13.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_13_shared_gate_up'
  %216 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %215, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0244', Output: 'model.language_model.layers.13.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n785'
  %217 = nn.fp32_router_logits(%214, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0245', Output: 'w_model_language_model_layers_13_mlp_gate_weight')): // f32[1,256] name='n787'
  %218 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %217, %w0): // (f32[1,8], i32[1,8]) name='n789'
  %219 = GetItem(%218, 1): // i32[1,8] name='n791'
  %220 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 13, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %219): // U8[14188544] name='n795'
  %221 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 13, Preactivated: True, %resident_base, %220, %layer_desc, %expert_offsets, %219, %214): // f32[1,8,512] name='n797'
  %222 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 13, %resident_base, %220, %layer_desc, %expert_offsets, %219, %221): // f32[8,2048] name='n798'
  %223 = GetItem(%212, 2): // f32[1,4] name='layer_13_2'
  %224 = GetItem(%218, 0): // f32[1,8] name='n794'
  %225 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %213, %214, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0242', Output: 'w_model_language_model_layers_13_mlp_shared_expert_gate_weight'), %216, %222, %223, %224): // f32[1,8192] name='n815'
  %226 = GetItem(%212, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_13_3'
  %227 = Call(Callee: 'decode_linear', %225, %226, const(i32[] : 11), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0246', Output: 'w_model_language_model_layers_14_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0247', Output: 'w_model_language_model_layers_14_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0248', Output: 'w_model_language_model_layers_14_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0249', Output: 'w_model_language_model_layers_14_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0250', Output: 'model.language_model.layers.14.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0251', Output: 'w_model_language_model_layers_14_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0252', Output: 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0252', Output: 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0253', Output: 'w_model_language_model_layers_14_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0254', Output: 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0254', Output: 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0255', Output: 'model.language_model.layers.14.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0256', Output: 'model.language_model.layers.14.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0257', Output: 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0257', Output: 'model.language_model.layers.14.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0258', Output: 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0258', Output: 'model.language_model.layers.14.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_14_call'
  %228 = GetItem(%227, 0): // f32[1,8192] name='layer_14_0'
  %229 = GetItem(%227, 1): // f32[1,2048] name='layer_14_1'
  %230 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %229, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0260', Output: 'model.language_model.layers.14.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_14_shared_gate_up'
  %231 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %230, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0261', Output: 'model.language_model.layers.14.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n826'
  %232 = nn.fp32_router_logits(%229, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0262', Output: 'w_model_language_model_layers_14_mlp_gate_weight')): // f32[1,256] name='n828'
  %233 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %232, %w0): // (f32[1,8], i32[1,8]) name='n830'
  %234 = GetItem(%233, 1): // i32[1,8] name='n832'
  %235 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 14, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %234): // U8[14188544] name='n836'
  %236 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 14, Preactivated: True, %resident_base, %235, %layer_desc, %expert_offsets, %234, %229): // f32[1,8,512] name='n838'
  %237 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 14, %resident_base, %235, %layer_desc, %expert_offsets, %234, %236): // f32[8,2048] name='n839'
  %238 = GetItem(%227, 2): // f32[1,4] name='layer_14_2'
  %239 = GetItem(%233, 0): // f32[1,8] name='n835'
  %240 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %228, %229, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0259', Output: 'w_model_language_model_layers_14_mlp_shared_expert_gate_weight'), %231, %237, %238, %239): // f32[1,8192] name='n856'
  %241 = GetItem(%182, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_11_3'
  %242 = GetItem(%182, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_11_4'
  %243 = Call(Callee: 'decode_qsa', %240, %241, const(i32[] : 3), %242, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0263', Output: 'w_model_language_model_layers_15_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0264', Output: 'w_model_language_model_layers_15_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0265', Output: 'model.language_model.layers.15.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0266', Output: 'w_model_language_model_layers_15_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0267', Output: 'w_model_language_model_layers_15_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0268', Output: 'w_model_language_model_layers_15_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0269', Output: 'w_model_language_model_layers_15_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0270', Output: 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0270', Output: 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0271', Output: 'w_model_language_model_layers_15_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0272', Output: 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0272', Output: 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0273', Output: 'model.language_model.layers.15.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0274', Output: 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0274', Output: 'model.language_model.layers.15.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0275', Output: 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0275', Output: 'model.language_model.layers.15.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_15_call'
  %244 = GetItem(%243, 0): // f32[1,8192] name='layer_15_0'
  %245 = GetItem(%243, 1): // f32[1,2048] name='layer_15_1'
  %246 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %245, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0277', Output: 'model.language_model.layers.15.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_15_shared_gate_up'
  %247 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %246, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0278', Output: 'model.language_model.layers.15.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n873'
  %248 = nn.fp32_router_logits(%245, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0279', Output: 'w_model_language_model_layers_15_mlp_gate_weight')): // f32[1,256] name='n875'
  %249 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %248, %w0): // (f32[1,8], i32[1,8]) name='n877'
  %250 = GetItem(%249, 1): // i32[1,8] name='n879'
  %251 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 15, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %250): // U8[14188544] name='n883'
  %252 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 15, Preactivated: True, %resident_base, %251, %layer_desc, %expert_offsets, %250, %245): // f32[1,8,512] name='n885'
  %253 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 15, %resident_base, %251, %layer_desc, %expert_offsets, %250, %252): // f32[8,2048] name='n886'
  %254 = GetItem(%243, 2): // f32[1,4] name='layer_15_2'
  %255 = GetItem(%249, 0): // f32[1,8] name='n882'
  %256 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %244, %245, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0276', Output: 'w_model_language_model_layers_15_mlp_shared_expert_gate_weight'), %247, %253, %254, %255): // f32[1,8192] name='n903'
  %257 = GetItem(%227, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_14_3'
  %258 = Call(Callee: 'decode_linear', %256, %257, const(i32[] : 12), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0280', Output: 'w_model_language_model_layers_16_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0281', Output: 'w_model_language_model_layers_16_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0282', Output: 'w_model_language_model_layers_16_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0283', Output: 'w_model_language_model_layers_16_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0284', Output: 'model.language_model.layers.16.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0285', Output: 'w_model_language_model_layers_16_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0286', Output: 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0286', Output: 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0287', Output: 'w_model_language_model_layers_16_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0288', Output: 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0288', Output: 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0289', Output: 'model.language_model.layers.16.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0290', Output: 'model.language_model.layers.16.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0291', Output: 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0291', Output: 'model.language_model.layers.16.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0292', Output: 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0292', Output: 'model.language_model.layers.16.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_16_call'
  %259 = GetItem(%258, 0): // f32[1,8192] name='layer_16_0'
  %260 = GetItem(%258, 1): // f32[1,2048] name='layer_16_1'
  %261 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %260, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0294', Output: 'model.language_model.layers.16.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_16_shared_gate_up'
  %262 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %261, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0295', Output: 'model.language_model.layers.16.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n914'
  %263 = nn.fp32_router_logits(%260, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0296', Output: 'w_model_language_model_layers_16_mlp_gate_weight')): // f32[1,256] name='n916'
  %264 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %263, %w0): // (f32[1,8], i32[1,8]) name='n918'
  %265 = GetItem(%264, 1): // i32[1,8] name='n920'
  %266 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 16, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %265): // U8[14188544] name='n924'
  %267 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 16, Preactivated: True, %resident_base, %266, %layer_desc, %expert_offsets, %265, %260): // f32[1,8,512] name='n926'
  %268 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 16, %resident_base, %266, %layer_desc, %expert_offsets, %265, %267): // f32[8,2048] name='n927'
  %269 = GetItem(%258, 2): // f32[1,4] name='layer_16_2'
  %270 = GetItem(%264, 0): // f32[1,8] name='n923'
  %271 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %259, %260, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0293', Output: 'w_model_language_model_layers_16_mlp_shared_expert_gate_weight'), %262, %268, %269, %270): // f32[1,8192] name='n944'
  %272 = GetItem(%258, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_16_3'
  %273 = Call(Callee: 'decode_linear', %271, %272, const(i32[] : 13), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0297', Output: 'w_model_language_model_layers_17_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0298', Output: 'w_model_language_model_layers_17_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0299', Output: 'w_model_language_model_layers_17_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0300', Output: 'w_model_language_model_layers_17_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0301', Output: 'model.language_model.layers.17.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0302', Output: 'w_model_language_model_layers_17_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0303', Output: 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0303', Output: 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0304', Output: 'w_model_language_model_layers_17_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0305', Output: 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0305', Output: 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0306', Output: 'model.language_model.layers.17.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0307', Output: 'model.language_model.layers.17.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0308', Output: 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0308', Output: 'model.language_model.layers.17.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0309', Output: 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0309', Output: 'model.language_model.layers.17.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_17_call'
  %274 = GetItem(%273, 0): // f32[1,8192] name='layer_17_0'
  %275 = GetItem(%273, 1): // f32[1,2048] name='layer_17_1'
  %276 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %275, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0311', Output: 'model.language_model.layers.17.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_17_shared_gate_up'
  %277 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %276, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0312', Output: 'model.language_model.layers.17.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n955'
  %278 = nn.fp32_router_logits(%275, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0313', Output: 'w_model_language_model_layers_17_mlp_gate_weight')): // f32[1,256] name='n957'
  %279 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %278, %w0): // (f32[1,8], i32[1,8]) name='n959'
  %280 = GetItem(%279, 1): // i32[1,8] name='n961'
  %281 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 17, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %280): // U8[14188544] name='n965'
  %282 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 17, Preactivated: True, %resident_base, %281, %layer_desc, %expert_offsets, %280, %275): // f32[1,8,512] name='n967'
  %283 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 17, %resident_base, %281, %layer_desc, %expert_offsets, %280, %282): // f32[8,2048] name='n968'
  %284 = GetItem(%273, 2): // f32[1,4] name='layer_17_2'
  %285 = GetItem(%279, 0): // f32[1,8] name='n964'
  %286 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %274, %275, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0310', Output: 'w_model_language_model_layers_17_mlp_shared_expert_gate_weight'), %277, %283, %284, %285): // f32[1,8192] name='n985'
  %287 = GetItem(%273, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_17_3'
  %288 = Call(Callee: 'decode_linear', %286, %287, const(i32[] : 14), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0314', Output: 'w_model_language_model_layers_18_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0315', Output: 'w_model_language_model_layers_18_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0316', Output: 'w_model_language_model_layers_18_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0317', Output: 'w_model_language_model_layers_18_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0318', Output: 'model.language_model.layers.18.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0319', Output: 'w_model_language_model_layers_18_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0320', Output: 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0320', Output: 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0321', Output: 'w_model_language_model_layers_18_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0322', Output: 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0322', Output: 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0323', Output: 'model.language_model.layers.18.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0324', Output: 'model.language_model.layers.18.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0325', Output: 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0325', Output: 'model.language_model.layers.18.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0326', Output: 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0326', Output: 'model.language_model.layers.18.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_18_call'
  %289 = GetItem(%288, 0): // f32[1,8192] name='layer_18_0'
  %290 = GetItem(%288, 1): // f32[1,2048] name='layer_18_1'
  %291 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %290, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0328', Output: 'model.language_model.layers.18.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_18_shared_gate_up'
  %292 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %291, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0329', Output: 'model.language_model.layers.18.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n996'
  %293 = nn.fp32_router_logits(%290, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0330', Output: 'w_model_language_model_layers_18_mlp_gate_weight')): // f32[1,256] name='n998'
  %294 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %293, %w0): // (f32[1,8], i32[1,8]) name='n1000'
  %295 = GetItem(%294, 1): // i32[1,8] name='n1002'
  %296 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 18, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %295): // U8[14188544] name='n1006'
  %297 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 18, Preactivated: True, %resident_base, %296, %layer_desc, %expert_offsets, %295, %290): // f32[1,8,512] name='n1008'
  %298 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 18, %resident_base, %296, %layer_desc, %expert_offsets, %295, %297): // f32[8,2048] name='n1009'
  %299 = GetItem(%288, 2): // f32[1,4] name='layer_18_2'
  %300 = GetItem(%294, 0): // f32[1,8] name='n1005'
  %301 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %289, %290, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0327', Output: 'w_model_language_model_layers_18_mlp_shared_expert_gate_weight'), %292, %298, %299, %300): // f32[1,8192] name='n1026'
  %302 = GetItem(%243, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_15_3'
  %303 = GetItem(%243, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_15_4'
  %304 = Call(Callee: 'decode_qsa', %301, %302, const(i32[] : 4), %303, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0331', Output: 'w_model_language_model_layers_19_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0332', Output: 'w_model_language_model_layers_19_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0333', Output: 'model.language_model.layers.19.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0334', Output: 'w_model_language_model_layers_19_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0335', Output: 'w_model_language_model_layers_19_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0336', Output: 'w_model_language_model_layers_19_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0337', Output: 'w_model_language_model_layers_19_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0338', Output: 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0338', Output: 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0339', Output: 'w_model_language_model_layers_19_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0340', Output: 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0340', Output: 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0341', Output: 'model.language_model.layers.19.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0342', Output: 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0342', Output: 'model.language_model.layers.19.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0343', Output: 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0343', Output: 'model.language_model.layers.19.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_19_call'
  %305 = GetItem(%304, 0): // f32[1,8192] name='layer_19_0'
  %306 = GetItem(%304, 1): // f32[1,2048] name='layer_19_1'
  %307 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %306, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0345', Output: 'model.language_model.layers.19.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_19_shared_gate_up'
  %308 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %307, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0346', Output: 'model.language_model.layers.19.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1043'
  %309 = nn.fp32_router_logits(%306, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0347', Output: 'w_model_language_model_layers_19_mlp_gate_weight')): // f32[1,256] name='n1045'
  %310 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %309, %w0): // (f32[1,8], i32[1,8]) name='n1047'
  %311 = GetItem(%310, 1): // i32[1,8] name='n1049'
  %312 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 19, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %311): // U8[14188544] name='n1053'
  %313 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 19, Preactivated: True, %resident_base, %312, %layer_desc, %expert_offsets, %311, %306): // f32[1,8,512] name='n1055'
  %314 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 19, %resident_base, %312, %layer_desc, %expert_offsets, %311, %313): // f32[8,2048] name='n1056'
  %315 = GetItem(%304, 2): // f32[1,4] name='layer_19_2'
  %316 = GetItem(%310, 0): // f32[1,8] name='n1052'
  %317 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %305, %306, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0344', Output: 'w_model_language_model_layers_19_mlp_shared_expert_gate_weight'), %308, %314, %315, %316): // f32[1,8192] name='n1073'
  %318 = GetItem(%288, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_18_3'
  %319 = Call(Callee: 'decode_linear', %317, %318, const(i32[] : 15), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0348', Output: 'w_model_language_model_layers_20_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0349', Output: 'w_model_language_model_layers_20_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0350', Output: 'w_model_language_model_layers_20_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0351', Output: 'w_model_language_model_layers_20_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0352', Output: 'model.language_model.layers.20.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0353', Output: 'w_model_language_model_layers_20_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0354', Output: 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0354', Output: 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0355', Output: 'w_model_language_model_layers_20_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0356', Output: 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0356', Output: 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0357', Output: 'model.language_model.layers.20.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0358', Output: 'model.language_model.layers.20.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0359', Output: 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0359', Output: 'model.language_model.layers.20.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0360', Output: 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0360', Output: 'model.language_model.layers.20.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_20_call'
  %320 = GetItem(%319, 0): // f32[1,8192] name='layer_20_0'
  %321 = GetItem(%319, 1): // f32[1,2048] name='layer_20_1'
  %322 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %321, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0362', Output: 'model.language_model.layers.20.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_20_shared_gate_up'
  %323 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %322, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0363', Output: 'model.language_model.layers.20.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1084'
  %324 = nn.fp32_router_logits(%321, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0364', Output: 'w_model_language_model_layers_20_mlp_gate_weight')): // f32[1,256] name='n1086'
  %325 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %324, %w0): // (f32[1,8], i32[1,8]) name='n1088'
  %326 = GetItem(%325, 1): // i32[1,8] name='n1090'
  %327 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 20, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %326): // U8[14188544] name='n1094'
  %328 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 20, Preactivated: True, %resident_base, %327, %layer_desc, %expert_offsets, %326, %321): // f32[1,8,512] name='n1096'
  %329 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 20, %resident_base, %327, %layer_desc, %expert_offsets, %326, %328): // f32[8,2048] name='n1097'
  %330 = GetItem(%319, 2): // f32[1,4] name='layer_20_2'
  %331 = GetItem(%325, 0): // f32[1,8] name='n1093'
  %332 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %320, %321, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0361', Output: 'w_model_language_model_layers_20_mlp_shared_expert_gate_weight'), %323, %329, %330, %331): // f32[1,8192] name='n1114'
  %333 = GetItem(%319, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_20_3'
  %334 = Call(Callee: 'decode_linear', %332, %333, const(i32[] : 16), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0365', Output: 'w_model_language_model_layers_21_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0366', Output: 'w_model_language_model_layers_21_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0367', Output: 'w_model_language_model_layers_21_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0368', Output: 'w_model_language_model_layers_21_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0369', Output: 'model.language_model.layers.21.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0370', Output: 'w_model_language_model_layers_21_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0371', Output: 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0371', Output: 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0372', Output: 'w_model_language_model_layers_21_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0373', Output: 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0373', Output: 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0374', Output: 'model.language_model.layers.21.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0375', Output: 'model.language_model.layers.21.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0376', Output: 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0376', Output: 'model.language_model.layers.21.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0377', Output: 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0377', Output: 'model.language_model.layers.21.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_21_call'
  %335 = GetItem(%334, 0): // f32[1,8192] name='layer_21_0'
  %336 = GetItem(%334, 1): // f32[1,2048] name='layer_21_1'
  %337 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %336, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0379', Output: 'model.language_model.layers.21.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_21_shared_gate_up'
  %338 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %337, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0380', Output: 'model.language_model.layers.21.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1125'
  %339 = nn.fp32_router_logits(%336, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0381', Output: 'w_model_language_model_layers_21_mlp_gate_weight')): // f32[1,256] name='n1127'
  %340 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %339, %w0): // (f32[1,8], i32[1,8]) name='n1129'
  %341 = GetItem(%340, 1): // i32[1,8] name='n1131'
  %342 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 21, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %341): // U8[14188544] name='n1135'
  %343 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 21, Preactivated: True, %resident_base, %342, %layer_desc, %expert_offsets, %341, %336): // f32[1,8,512] name='n1137'
  %344 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 21, %resident_base, %342, %layer_desc, %expert_offsets, %341, %343): // f32[8,2048] name='n1138'
  %345 = GetItem(%334, 2): // f32[1,4] name='layer_21_2'
  %346 = GetItem(%340, 0): // f32[1,8] name='n1134'
  %347 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %335, %336, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0378', Output: 'w_model_language_model_layers_21_mlp_shared_expert_gate_weight'), %338, %344, %345, %346): // f32[1,8192] name='n1155'
  %348 = GetItem(%334, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_21_3'
  %349 = Call(Callee: 'decode_linear', %347, %348, const(i32[] : 17), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0382', Output: 'w_model_language_model_layers_22_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0383', Output: 'w_model_language_model_layers_22_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0384', Output: 'w_model_language_model_layers_22_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0385', Output: 'w_model_language_model_layers_22_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0386', Output: 'model.language_model.layers.22.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0387', Output: 'w_model_language_model_layers_22_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0388', Output: 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0388', Output: 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0389', Output: 'w_model_language_model_layers_22_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0390', Output: 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0390', Output: 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0391', Output: 'model.language_model.layers.22.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0392', Output: 'model.language_model.layers.22.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0393', Output: 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0393', Output: 'model.language_model.layers.22.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0394', Output: 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0394', Output: 'model.language_model.layers.22.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_22_call'
  %350 = GetItem(%349, 0): // f32[1,8192] name='layer_22_0'
  %351 = GetItem(%349, 1): // f32[1,2048] name='layer_22_1'
  %352 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %351, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0396', Output: 'model.language_model.layers.22.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_22_shared_gate_up'
  %353 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %352, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0397', Output: 'model.language_model.layers.22.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1166'
  %354 = nn.fp32_router_logits(%351, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0398', Output: 'w_model_language_model_layers_22_mlp_gate_weight')): // f32[1,256] name='n1168'
  %355 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %354, %w0): // (f32[1,8], i32[1,8]) name='n1170'
  %356 = GetItem(%355, 1): // i32[1,8] name='n1172'
  %357 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 22, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %356): // U8[14188544] name='n1176'
  %358 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 22, Preactivated: True, %resident_base, %357, %layer_desc, %expert_offsets, %356, %351): // f32[1,8,512] name='n1178'
  %359 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 22, %resident_base, %357, %layer_desc, %expert_offsets, %356, %358): // f32[8,2048] name='n1179'
  %360 = GetItem(%349, 2): // f32[1,4] name='layer_22_2'
  %361 = GetItem(%355, 0): // f32[1,8] name='n1175'
  %362 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %350, %351, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0395', Output: 'w_model_language_model_layers_22_mlp_shared_expert_gate_weight'), %353, %359, %360, %361): // f32[1,8192] name='n1196'
  %363 = GetItem(%304, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_19_3'
  %364 = GetItem(%304, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_19_4'
  %365 = Call(Callee: 'decode_qsa', %362, %363, const(i32[] : 5), %364, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0399', Output: 'w_model_language_model_layers_23_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0400', Output: 'w_model_language_model_layers_23_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0401', Output: 'model.language_model.layers.23.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0402', Output: 'w_model_language_model_layers_23_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0403', Output: 'w_model_language_model_layers_23_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0404', Output: 'w_model_language_model_layers_23_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0405', Output: 'w_model_language_model_layers_23_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0406', Output: 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0406', Output: 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0407', Output: 'w_model_language_model_layers_23_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0408', Output: 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0408', Output: 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0409', Output: 'model.language_model.layers.23.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0410', Output: 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0410', Output: 'model.language_model.layers.23.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0411', Output: 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0411', Output: 'model.language_model.layers.23.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_23_call'
  %366 = GetItem(%365, 0): // f32[1,8192] name='layer_23_0'
  %367 = GetItem(%365, 1): // f32[1,2048] name='layer_23_1'
  %368 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %367, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0413', Output: 'model.language_model.layers.23.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_23_shared_gate_up'
  %369 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %368, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0414', Output: 'model.language_model.layers.23.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1213'
  %370 = nn.fp32_router_logits(%367, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0415', Output: 'w_model_language_model_layers_23_mlp_gate_weight')): // f32[1,256] name='n1215'
  %371 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %370, %w0): // (f32[1,8], i32[1,8]) name='n1217'
  %372 = GetItem(%371, 1): // i32[1,8] name='n1219'
  %373 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 23, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %372): // U8[14188544] name='n1223'
  %374 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 23, Preactivated: True, %resident_base, %373, %layer_desc, %expert_offsets, %372, %367): // f32[1,8,512] name='n1225'
  %375 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 23, %resident_base, %373, %layer_desc, %expert_offsets, %372, %374): // f32[8,2048] name='n1226'
  %376 = GetItem(%365, 2): // f32[1,4] name='layer_23_2'
  %377 = GetItem(%371, 0): // f32[1,8] name='n1222'
  %378 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %366, %367, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0412', Output: 'w_model_language_model_layers_23_mlp_shared_expert_gate_weight'), %369, %375, %376, %377): // f32[1,8192] name='n1243'
  %379 = GetItem(%349, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_22_3'
  %380 = Call(Callee: 'decode_linear', %378, %379, const(i32[] : 18), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0416', Output: 'w_model_language_model_layers_24_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0417', Output: 'w_model_language_model_layers_24_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0418', Output: 'w_model_language_model_layers_24_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0419', Output: 'w_model_language_model_layers_24_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0420', Output: 'model.language_model.layers.24.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0421', Output: 'w_model_language_model_layers_24_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0422', Output: 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0422', Output: 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0423', Output: 'w_model_language_model_layers_24_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0424', Output: 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0424', Output: 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0425', Output: 'model.language_model.layers.24.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0426', Output: 'model.language_model.layers.24.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0427', Output: 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0427', Output: 'model.language_model.layers.24.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0428', Output: 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0428', Output: 'model.language_model.layers.24.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_24_call'
  %381 = GetItem(%380, 0): // f32[1,8192] name='layer_24_0'
  %382 = GetItem(%380, 1): // f32[1,2048] name='layer_24_1'
  %383 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %382, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0430', Output: 'model.language_model.layers.24.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_24_shared_gate_up'
  %384 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %383, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0431', Output: 'model.language_model.layers.24.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1254'
  %385 = nn.fp32_router_logits(%382, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0432', Output: 'w_model_language_model_layers_24_mlp_gate_weight')): // f32[1,256] name='n1256'
  %386 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %385, %w0): // (f32[1,8], i32[1,8]) name='n1258'
  %387 = GetItem(%386, 1): // i32[1,8] name='n1260'
  %388 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 24, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %387): // U8[14188544] name='n1264'
  %389 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 24, Preactivated: True, %resident_base, %388, %layer_desc, %expert_offsets, %387, %382): // f32[1,8,512] name='n1266'
  %390 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 24, %resident_base, %388, %layer_desc, %expert_offsets, %387, %389): // f32[8,2048] name='n1267'
  %391 = GetItem(%380, 2): // f32[1,4] name='layer_24_2'
  %392 = GetItem(%386, 0): // f32[1,8] name='n1263'
  %393 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %381, %382, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0429', Output: 'w_model_language_model_layers_24_mlp_shared_expert_gate_weight'), %384, %390, %391, %392): // f32[1,8192] name='n1284'
  %394 = GetItem(%380, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_24_3'
  %395 = Call(Callee: 'decode_linear', %393, %394, const(i32[] : 19), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0433', Output: 'w_model_language_model_layers_25_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0434', Output: 'w_model_language_model_layers_25_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0435', Output: 'w_model_language_model_layers_25_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0436', Output: 'w_model_language_model_layers_25_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0437', Output: 'model.language_model.layers.25.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0438', Output: 'w_model_language_model_layers_25_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0439', Output: 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0439', Output: 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0440', Output: 'w_model_language_model_layers_25_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0441', Output: 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0441', Output: 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0442', Output: 'model.language_model.layers.25.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0443', Output: 'model.language_model.layers.25.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0444', Output: 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0444', Output: 'model.language_model.layers.25.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0445', Output: 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0445', Output: 'model.language_model.layers.25.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_25_call'
  %396 = GetItem(%395, 0): // f32[1,8192] name='layer_25_0'
  %397 = GetItem(%395, 1): // f32[1,2048] name='layer_25_1'
  %398 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %397, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0447', Output: 'model.language_model.layers.25.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_25_shared_gate_up'
  %399 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %398, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0448', Output: 'model.language_model.layers.25.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1295'
  %400 = nn.fp32_router_logits(%397, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0449', Output: 'w_model_language_model_layers_25_mlp_gate_weight')): // f32[1,256] name='n1297'
  %401 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %400, %w0): // (f32[1,8], i32[1,8]) name='n1299'
  %402 = GetItem(%401, 1): // i32[1,8] name='n1301'
  %403 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 25, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %402): // U8[14188544] name='n1305'
  %404 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 25, Preactivated: True, %resident_base, %403, %layer_desc, %expert_offsets, %402, %397): // f32[1,8,512] name='n1307'
  %405 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 25, %resident_base, %403, %layer_desc, %expert_offsets, %402, %404): // f32[8,2048] name='n1308'
  %406 = GetItem(%395, 2): // f32[1,4] name='layer_25_2'
  %407 = GetItem(%401, 0): // f32[1,8] name='n1304'
  %408 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %396, %397, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0446', Output: 'w_model_language_model_layers_25_mlp_shared_expert_gate_weight'), %399, %405, %406, %407): // f32[1,8192] name='n1325'
  %409 = GetItem(%395, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_25_3'
  %410 = Call(Callee: 'decode_linear', %408, %409, const(i32[] : 20), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0450', Output: 'w_model_language_model_layers_26_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0451', Output: 'w_model_language_model_layers_26_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0452', Output: 'w_model_language_model_layers_26_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0453', Output: 'w_model_language_model_layers_26_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0454', Output: 'model.language_model.layers.26.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0455', Output: 'w_model_language_model_layers_26_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0456', Output: 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0456', Output: 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0457', Output: 'w_model_language_model_layers_26_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0458', Output: 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0458', Output: 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0459', Output: 'model.language_model.layers.26.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0460', Output: 'model.language_model.layers.26.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0461', Output: 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0461', Output: 'model.language_model.layers.26.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0462', Output: 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0462', Output: 'model.language_model.layers.26.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_26_call'
  %411 = GetItem(%410, 0): // f32[1,8192] name='layer_26_0'
  %412 = GetItem(%410, 1): // f32[1,2048] name='layer_26_1'
  %413 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %412, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0464', Output: 'model.language_model.layers.26.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_26_shared_gate_up'
  %414 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %413, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0465', Output: 'model.language_model.layers.26.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1336'
  %415 = nn.fp32_router_logits(%412, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0466', Output: 'w_model_language_model_layers_26_mlp_gate_weight')): // f32[1,256] name='n1338'
  %416 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %415, %w0): // (f32[1,8], i32[1,8]) name='n1340'
  %417 = GetItem(%416, 1): // i32[1,8] name='n1342'
  %418 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 26, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %417): // U8[14188544] name='n1346'
  %419 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 26, Preactivated: True, %resident_base, %418, %layer_desc, %expert_offsets, %417, %412): // f32[1,8,512] name='n1348'
  %420 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 26, %resident_base, %418, %layer_desc, %expert_offsets, %417, %419): // f32[8,2048] name='n1349'
  %421 = GetItem(%410, 2): // f32[1,4] name='layer_26_2'
  %422 = GetItem(%416, 0): // f32[1,8] name='n1345'
  %423 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %411, %412, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0463', Output: 'w_model_language_model_layers_26_mlp_shared_expert_gate_weight'), %414, %420, %421, %422): // f32[1,8192] name='n1366'
  %424 = GetItem(%365, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_23_3'
  %425 = GetItem(%365, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_23_4'
  %426 = Call(Callee: 'decode_qsa', %423, %424, const(i32[] : 6), %425, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0467', Output: 'w_model_language_model_layers_27_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0468', Output: 'w_model_language_model_layers_27_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0469', Output: 'model.language_model.layers.27.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0470', Output: 'w_model_language_model_layers_27_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0471', Output: 'w_model_language_model_layers_27_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0472', Output: 'w_model_language_model_layers_27_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0473', Output: 'w_model_language_model_layers_27_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0474', Output: 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0474', Output: 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0475', Output: 'w_model_language_model_layers_27_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0476', Output: 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0476', Output: 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0477', Output: 'model.language_model.layers.27.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0478', Output: 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0478', Output: 'model.language_model.layers.27.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0479', Output: 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0479', Output: 'model.language_model.layers.27.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_27_call'
  %427 = GetItem(%426, 0): // f32[1,8192] name='layer_27_0'
  %428 = GetItem(%426, 1): // f32[1,2048] name='layer_27_1'
  %429 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %428, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0481', Output: 'model.language_model.layers.27.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_27_shared_gate_up'
  %430 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %429, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0482', Output: 'model.language_model.layers.27.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1383'
  %431 = nn.fp32_router_logits(%428, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0483', Output: 'w_model_language_model_layers_27_mlp_gate_weight')): // f32[1,256] name='n1385'
  %432 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %431, %w0): // (f32[1,8], i32[1,8]) name='n1387'
  %433 = GetItem(%432, 1): // i32[1,8] name='n1389'
  %434 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 27, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %433): // U8[14188544] name='n1393'
  %435 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 27, Preactivated: True, %resident_base, %434, %layer_desc, %expert_offsets, %433, %428): // f32[1,8,512] name='n1395'
  %436 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 27, %resident_base, %434, %layer_desc, %expert_offsets, %433, %435): // f32[8,2048] name='n1396'
  %437 = GetItem(%426, 2): // f32[1,4] name='layer_27_2'
  %438 = GetItem(%432, 0): // f32[1,8] name='n1392'
  %439 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %427, %428, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0480', Output: 'w_model_language_model_layers_27_mlp_shared_expert_gate_weight'), %430, %436, %437, %438): // f32[1,8192] name='n1413'
  %440 = GetItem(%410, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_26_3'
  %441 = Call(Callee: 'decode_linear', %439, %440, const(i32[] : 21), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0484', Output: 'w_model_language_model_layers_28_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0485', Output: 'w_model_language_model_layers_28_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0486', Output: 'w_model_language_model_layers_28_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0487', Output: 'w_model_language_model_layers_28_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0488', Output: 'model.language_model.layers.28.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0489', Output: 'w_model_language_model_layers_28_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0490', Output: 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0490', Output: 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0491', Output: 'w_model_language_model_layers_28_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0492', Output: 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0492', Output: 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0493', Output: 'model.language_model.layers.28.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0494', Output: 'model.language_model.layers.28.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0495', Output: 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0495', Output: 'model.language_model.layers.28.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0496', Output: 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0496', Output: 'model.language_model.layers.28.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_28_call'
  %442 = GetItem(%441, 0): // f32[1,8192] name='layer_28_0'
  %443 = GetItem(%441, 1): // f32[1,2048] name='layer_28_1'
  %444 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %443, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0498', Output: 'model.language_model.layers.28.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_28_shared_gate_up'
  %445 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %444, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0499', Output: 'model.language_model.layers.28.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1424'
  %446 = nn.fp32_router_logits(%443, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0500', Output: 'w_model_language_model_layers_28_mlp_gate_weight')): // f32[1,256] name='n1426'
  %447 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %446, %w0): // (f32[1,8], i32[1,8]) name='n1428'
  %448 = GetItem(%447, 1): // i32[1,8] name='n1430'
  %449 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 28, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %448): // U8[14188544] name='n1434'
  %450 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 28, Preactivated: True, %resident_base, %449, %layer_desc, %expert_offsets, %448, %443): // f32[1,8,512] name='n1436'
  %451 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 28, %resident_base, %449, %layer_desc, %expert_offsets, %448, %450): // f32[8,2048] name='n1437'
  %452 = GetItem(%441, 2): // f32[1,4] name='layer_28_2'
  %453 = GetItem(%447, 0): // f32[1,8] name='n1433'
  %454 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %442, %443, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0497', Output: 'w_model_language_model_layers_28_mlp_shared_expert_gate_weight'), %445, %451, %452, %453): // f32[1,8192] name='n1454'
  %455 = GetItem(%441, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_28_3'
  %456 = Call(Callee: 'decode_linear', %454, %455, const(i32[] : 22), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0501', Output: 'w_model_language_model_layers_29_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0502', Output: 'w_model_language_model_layers_29_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0503', Output: 'w_model_language_model_layers_29_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0504', Output: 'w_model_language_model_layers_29_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0505', Output: 'model.language_model.layers.29.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0506', Output: 'w_model_language_model_layers_29_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0507', Output: 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0507', Output: 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0508', Output: 'w_model_language_model_layers_29_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0509', Output: 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0509', Output: 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0510', Output: 'model.language_model.layers.29.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0511', Output: 'model.language_model.layers.29.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0512', Output: 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0512', Output: 'model.language_model.layers.29.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0513', Output: 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0513', Output: 'model.language_model.layers.29.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_29_call'
  %457 = GetItem(%456, 0): // f32[1,8192] name='layer_29_0'
  %458 = GetItem(%456, 1): // f32[1,2048] name='layer_29_1'
  %459 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %458, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0515', Output: 'model.language_model.layers.29.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_29_shared_gate_up'
  %460 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %459, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0516', Output: 'model.language_model.layers.29.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1465'
  %461 = nn.fp32_router_logits(%458, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0517', Output: 'w_model_language_model_layers_29_mlp_gate_weight')): // f32[1,256] name='n1467'
  %462 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %461, %w0): // (f32[1,8], i32[1,8]) name='n1469'
  %463 = GetItem(%462, 1): // i32[1,8] name='n1471'
  %464 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 29, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %463): // U8[14188544] name='n1475'
  %465 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 29, Preactivated: True, %resident_base, %464, %layer_desc, %expert_offsets, %463, %458): // f32[1,8,512] name='n1477'
  %466 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 29, %resident_base, %464, %layer_desc, %expert_offsets, %463, %465): // f32[8,2048] name='n1478'
  %467 = GetItem(%456, 2): // f32[1,4] name='layer_29_2'
  %468 = GetItem(%462, 0): // f32[1,8] name='n1474'
  %469 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %457, %458, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0514', Output: 'w_model_language_model_layers_29_mlp_shared_expert_gate_weight'), %460, %466, %467, %468): // f32[1,8192] name='n1495'
  %470 = GetItem(%456, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_29_3'
  %471 = Call(Callee: 'decode_linear', %469, %470, const(i32[] : 23), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0518', Output: 'w_model_language_model_layers_30_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0519', Output: 'w_model_language_model_layers_30_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0520', Output: 'w_model_language_model_layers_30_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0521', Output: 'w_model_language_model_layers_30_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0522', Output: 'model.language_model.layers.30.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0523', Output: 'w_model_language_model_layers_30_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0524', Output: 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0524', Output: 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0525', Output: 'w_model_language_model_layers_30_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0526', Output: 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0526', Output: 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0527', Output: 'model.language_model.layers.30.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0528', Output: 'model.language_model.layers.30.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0529', Output: 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0529', Output: 'model.language_model.layers.30.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0530', Output: 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0530', Output: 'model.language_model.layers.30.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_30_call'
  %472 = GetItem(%471, 0): // f32[1,8192] name='layer_30_0'
  %473 = GetItem(%471, 1): // f32[1,2048] name='layer_30_1'
  %474 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %473, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0532', Output: 'model.language_model.layers.30.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_30_shared_gate_up'
  %475 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %474, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0533', Output: 'model.language_model.layers.30.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1506'
  %476 = nn.fp32_router_logits(%473, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0534', Output: 'w_model_language_model_layers_30_mlp_gate_weight')): // f32[1,256] name='n1508'
  %477 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %476, %w0): // (f32[1,8], i32[1,8]) name='n1510'
  %478 = GetItem(%477, 1): // i32[1,8] name='n1512'
  %479 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 30, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %478): // U8[14188544] name='n1516'
  %480 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 30, Preactivated: True, %resident_base, %479, %layer_desc, %expert_offsets, %478, %473): // f32[1,8,512] name='n1518'
  %481 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 30, %resident_base, %479, %layer_desc, %expert_offsets, %478, %480): // f32[8,2048] name='n1519'
  %482 = GetItem(%471, 2): // f32[1,4] name='layer_30_2'
  %483 = GetItem(%477, 0): // f32[1,8] name='n1515'
  %484 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %472, %473, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0531', Output: 'w_model_language_model_layers_30_mlp_shared_expert_gate_weight'), %475, %481, %482, %483): // f32[1,8192] name='n1536'
  %485 = GetItem(%426, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_27_3'
  %486 = GetItem(%426, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_27_4'
  %487 = Call(Callee: 'decode_qsa', %484, %485, const(i32[] : 7), %486, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0535', Output: 'w_model_language_model_layers_31_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0536', Output: 'w_model_language_model_layers_31_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0537', Output: 'model.language_model.layers.31.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0538', Output: 'w_model_language_model_layers_31_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0539', Output: 'w_model_language_model_layers_31_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0540', Output: 'w_model_language_model_layers_31_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0541', Output: 'w_model_language_model_layers_31_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0542', Output: 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0542', Output: 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0543', Output: 'w_model_language_model_layers_31_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0544', Output: 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0544', Output: 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0545', Output: 'model.language_model.layers.31.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0546', Output: 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0546', Output: 'model.language_model.layers.31.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0547', Output: 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0547', Output: 'model.language_model.layers.31.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_31_call'
  %488 = GetItem(%487, 0): // f32[1,8192] name='layer_31_0'
  %489 = GetItem(%487, 1): // f32[1,2048] name='layer_31_1'
  %490 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %489, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0549', Output: 'model.language_model.layers.31.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_31_shared_gate_up'
  %491 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %490, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0550', Output: 'model.language_model.layers.31.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1553'
  %492 = nn.fp32_router_logits(%489, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0551', Output: 'w_model_language_model_layers_31_mlp_gate_weight')): // f32[1,256] name='n1555'
  %493 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %492, %w0): // (f32[1,8], i32[1,8]) name='n1557'
  %494 = GetItem(%493, 1): // i32[1,8] name='n1559'
  %495 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 31, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %494): // U8[14188544] name='n1563'
  %496 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 31, Preactivated: True, %resident_base, %495, %layer_desc, %expert_offsets, %494, %489): // f32[1,8,512] name='n1565'
  %497 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 31, %resident_base, %495, %layer_desc, %expert_offsets, %494, %496): // f32[8,2048] name='n1566'
  %498 = GetItem(%487, 2): // f32[1,4] name='layer_31_2'
  %499 = GetItem(%493, 0): // f32[1,8] name='n1562'
  %500 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %488, %489, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0548', Output: 'w_model_language_model_layers_31_mlp_shared_expert_gate_weight'), %491, %497, %498, %499): // f32[1,8192] name='n1583'
  %501 = GetItem(%471, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_30_3'
  %502 = Call(Callee: 'decode_linear', %500, %501, const(i32[] : 24), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0552', Output: 'w_model_language_model_layers_32_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0553', Output: 'w_model_language_model_layers_32_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0554', Output: 'w_model_language_model_layers_32_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0555', Output: 'w_model_language_model_layers_32_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0556', Output: 'model.language_model.layers.32.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0557', Output: 'w_model_language_model_layers_32_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0558', Output: 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0558', Output: 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0559', Output: 'w_model_language_model_layers_32_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0560', Output: 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0560', Output: 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0561', Output: 'model.language_model.layers.32.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0562', Output: 'model.language_model.layers.32.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0563', Output: 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0563', Output: 'model.language_model.layers.32.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0564', Output: 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0564', Output: 'model.language_model.layers.32.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_32_call'
  %503 = GetItem(%502, 0): // f32[1,8192] name='layer_32_0'
  %504 = GetItem(%502, 1): // f32[1,2048] name='layer_32_1'
  %505 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %504, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0566', Output: 'model.language_model.layers.32.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_32_shared_gate_up'
  %506 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %505, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0567', Output: 'model.language_model.layers.32.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1594'
  %507 = nn.fp32_router_logits(%504, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0568', Output: 'w_model_language_model_layers_32_mlp_gate_weight')): // f32[1,256] name='n1596'
  %508 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %507, %w0): // (f32[1,8], i32[1,8]) name='n1598'
  %509 = GetItem(%508, 1): // i32[1,8] name='n1600'
  %510 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 32, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %509): // U8[14188544] name='n1604'
  %511 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 32, Preactivated: True, %resident_base, %510, %layer_desc, %expert_offsets, %509, %504): // f32[1,8,512] name='n1606'
  %512 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 32, %resident_base, %510, %layer_desc, %expert_offsets, %509, %511): // f32[8,2048] name='n1607'
  %513 = GetItem(%502, 2): // f32[1,4] name='layer_32_2'
  %514 = GetItem(%508, 0): // f32[1,8] name='n1603'
  %515 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %503, %504, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0565', Output: 'w_model_language_model_layers_32_mlp_shared_expert_gate_weight'), %506, %512, %513, %514): // f32[1,8192] name='n1624'
  %516 = GetItem(%502, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_32_3'
  %517 = Call(Callee: 'decode_linear', %515, %516, const(i32[] : 25), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0569', Output: 'w_model_language_model_layers_33_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0570', Output: 'w_model_language_model_layers_33_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0571', Output: 'w_model_language_model_layers_33_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0572', Output: 'w_model_language_model_layers_33_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0573', Output: 'model.language_model.layers.33.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0574', Output: 'w_model_language_model_layers_33_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0575', Output: 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0575', Output: 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0576', Output: 'w_model_language_model_layers_33_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0577', Output: 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0577', Output: 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0578', Output: 'model.language_model.layers.33.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0579', Output: 'model.language_model.layers.33.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0580', Output: 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0580', Output: 'model.language_model.layers.33.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0581', Output: 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0581', Output: 'model.language_model.layers.33.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_33_call'
  %518 = GetItem(%517, 0): // f32[1,8192] name='layer_33_0'
  %519 = GetItem(%517, 1): // f32[1,2048] name='layer_33_1'
  %520 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %519, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0583', Output: 'model.language_model.layers.33.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_33_shared_gate_up'
  %521 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %520, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0584', Output: 'model.language_model.layers.33.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1635'
  %522 = nn.fp32_router_logits(%519, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0585', Output: 'w_model_language_model_layers_33_mlp_gate_weight')): // f32[1,256] name='n1637'
  %523 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %522, %w0): // (f32[1,8], i32[1,8]) name='n1639'
  %524 = GetItem(%523, 1): // i32[1,8] name='n1641'
  %525 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 33, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %524): // U8[14188544] name='n1645'
  %526 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 33, Preactivated: True, %resident_base, %525, %layer_desc, %expert_offsets, %524, %519): // f32[1,8,512] name='n1647'
  %527 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 33, %resident_base, %525, %layer_desc, %expert_offsets, %524, %526): // f32[8,2048] name='n1648'
  %528 = GetItem(%517, 2): // f32[1,4] name='layer_33_2'
  %529 = GetItem(%523, 0): // f32[1,8] name='n1644'
  %530 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %518, %519, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0582', Output: 'w_model_language_model_layers_33_mlp_shared_expert_gate_weight'), %521, %527, %528, %529): // f32[1,8192] name='n1665'
  %531 = GetItem(%517, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_33_3'
  %532 = Call(Callee: 'decode_linear', %530, %531, const(i32[] : 26), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0586', Output: 'w_model_language_model_layers_34_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0587', Output: 'w_model_language_model_layers_34_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0588', Output: 'w_model_language_model_layers_34_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0589', Output: 'w_model_language_model_layers_34_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0590', Output: 'model.language_model.layers.34.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0591', Output: 'w_model_language_model_layers_34_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0592', Output: 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0592', Output: 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0593', Output: 'w_model_language_model_layers_34_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0594', Output: 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0594', Output: 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0595', Output: 'model.language_model.layers.34.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0596', Output: 'model.language_model.layers.34.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0597', Output: 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0597', Output: 'model.language_model.layers.34.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0598', Output: 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0598', Output: 'model.language_model.layers.34.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_34_call'
  %533 = GetItem(%532, 0): // f32[1,8192] name='layer_34_0'
  %534 = GetItem(%532, 1): // f32[1,2048] name='layer_34_1'
  %535 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %534, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0600', Output: 'model.language_model.layers.34.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_34_shared_gate_up'
  %536 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %535, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0601', Output: 'model.language_model.layers.34.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1676'
  %537 = nn.fp32_router_logits(%534, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0602', Output: 'w_model_language_model_layers_34_mlp_gate_weight')): // f32[1,256] name='n1678'
  %538 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %537, %w0): // (f32[1,8], i32[1,8]) name='n1680'
  %539 = GetItem(%538, 1): // i32[1,8] name='n1682'
  %540 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 34, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %539): // U8[14188544] name='n1686'
  %541 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 34, Preactivated: True, %resident_base, %540, %layer_desc, %expert_offsets, %539, %534): // f32[1,8,512] name='n1688'
  %542 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 34, %resident_base, %540, %layer_desc, %expert_offsets, %539, %541): // f32[8,2048] name='n1689'
  %543 = GetItem(%532, 2): // f32[1,4] name='layer_34_2'
  %544 = GetItem(%538, 0): // f32[1,8] name='n1685'
  %545 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %533, %534, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0599', Output: 'w_model_language_model_layers_34_mlp_shared_expert_gate_weight'), %536, %542, %543, %544): // f32[1,8192] name='n1706'
  %546 = GetItem(%487, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_31_3'
  %547 = GetItem(%487, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_31_4'
  %548 = Call(Callee: 'decode_qsa', %545, %546, const(i32[] : 8), %547, const(bool[] : False), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0603', Output: 'w_model_language_model_layers_35_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0604', Output: 'w_model_language_model_layers_35_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0605', Output: 'model.language_model.layers.35.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0606', Output: 'w_model_language_model_layers_35_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0607', Output: 'w_model_language_model_layers_35_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0608', Output: 'w_model_language_model_layers_35_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0609', Output: 'w_model_language_model_layers_35_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0610', Output: 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0610', Output: 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0611', Output: 'w_model_language_model_layers_35_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0612', Output: 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0612', Output: 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0613', Output: 'model.language_model.layers.35.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0614', Output: 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0614', Output: 'model.language_model.layers.35.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0615', Output: 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0615', Output: 'model.language_model.layers.35.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_35_call'
  %549 = GetItem(%548, 0): // f32[1,8192] name='layer_35_0'
  %550 = GetItem(%548, 1): // f32[1,2048] name='layer_35_1'
  %551 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %550, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0617', Output: 'model.language_model.layers.35.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_35_shared_gate_up'
  %552 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %551, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0618', Output: 'model.language_model.layers.35.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1723'
  %553 = nn.fp32_router_logits(%550, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0619', Output: 'w_model_language_model_layers_35_mlp_gate_weight')): // f32[1,256] name='n1725'
  %554 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %553, %w0): // (f32[1,8], i32[1,8]) name='n1727'
  %555 = GetItem(%554, 1): // i32[1,8] name='n1729'
  %556 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 35, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %555): // U8[14188544] name='n1733'
  %557 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 35, Preactivated: True, %resident_base, %556, %layer_desc, %expert_offsets, %555, %550): // f32[1,8,512] name='n1735'
  %558 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 35, %resident_base, %556, %layer_desc, %expert_offsets, %555, %557): // f32[8,2048] name='n1736'
  %559 = GetItem(%548, 2): // f32[1,4] name='layer_35_2'
  %560 = GetItem(%554, 0): // f32[1,8] name='n1732'
  %561 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %549, %550, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0616', Output: 'w_model_language_model_layers_35_mlp_shared_expert_gate_weight'), %552, %558, %559, %560): // f32[1,8192] name='n1753'
  %562 = GetItem(%532, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_34_3'
  %563 = Call(Callee: 'decode_linear', %561, %562, const(i32[] : 27), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0620', Output: 'w_model_language_model_layers_36_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0621', Output: 'w_model_language_model_layers_36_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0622', Output: 'w_model_language_model_layers_36_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0623', Output: 'w_model_language_model_layers_36_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0624', Output: 'model.language_model.layers.36.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0625', Output: 'w_model_language_model_layers_36_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0626', Output: 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0626', Output: 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0627', Output: 'w_model_language_model_layers_36_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0628', Output: 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0628', Output: 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0629', Output: 'model.language_model.layers.36.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0630', Output: 'model.language_model.layers.36.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0631', Output: 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0631', Output: 'model.language_model.layers.36.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0632', Output: 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0632', Output: 'model.language_model.layers.36.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_36_call'
  %564 = GetItem(%563, 0): // f32[1,8192] name='layer_36_0'
  %565 = GetItem(%563, 1): // f32[1,2048] name='layer_36_1'
  %566 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %565, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0634', Output: 'model.language_model.layers.36.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_36_shared_gate_up'
  %567 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %566, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0635', Output: 'model.language_model.layers.36.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1764'
  %568 = nn.fp32_router_logits(%565, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0636', Output: 'w_model_language_model_layers_36_mlp_gate_weight')): // f32[1,256] name='n1766'
  %569 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %568, %w0): // (f32[1,8], i32[1,8]) name='n1768'
  %570 = GetItem(%569, 1): // i32[1,8] name='n1770'
  %571 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 36, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %570): // U8[14188544] name='n1774'
  %572 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 36, Preactivated: True, %resident_base, %571, %layer_desc, %expert_offsets, %570, %565): // f32[1,8,512] name='n1776'
  %573 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 36, %resident_base, %571, %layer_desc, %expert_offsets, %570, %572): // f32[8,2048] name='n1777'
  %574 = GetItem(%563, 2): // f32[1,4] name='layer_36_2'
  %575 = GetItem(%569, 0): // f32[1,8] name='n1773'
  %576 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %564, %565, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0633', Output: 'w_model_language_model_layers_36_mlp_shared_expert_gate_weight'), %567, %573, %574, %575): // f32[1,8192] name='n1794'
  %577 = GetItem(%563, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_36_3'
  %578 = Call(Callee: 'decode_linear', %576, %577, const(i32[] : 28), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0637', Output: 'w_model_language_model_layers_37_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0638', Output: 'w_model_language_model_layers_37_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0639', Output: 'w_model_language_model_layers_37_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0640', Output: 'w_model_language_model_layers_37_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0641', Output: 'model.language_model.layers.37.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0642', Output: 'w_model_language_model_layers_37_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0643', Output: 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0643', Output: 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0644', Output: 'w_model_language_model_layers_37_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0645', Output: 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0645', Output: 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0646', Output: 'model.language_model.layers.37.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0647', Output: 'model.language_model.layers.37.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0648', Output: 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0648', Output: 'model.language_model.layers.37.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0649', Output: 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0649', Output: 'model.language_model.layers.37.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_37_call'
  %579 = GetItem(%578, 0): // f32[1,8192] name='layer_37_0'
  %580 = GetItem(%578, 1): // f32[1,2048] name='layer_37_1'
  %581 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %580, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0651', Output: 'model.language_model.layers.37.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_37_shared_gate_up'
  %582 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %581, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0652', Output: 'model.language_model.layers.37.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1805'
  %583 = nn.fp32_router_logits(%580, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0653', Output: 'w_model_language_model_layers_37_mlp_gate_weight')): // f32[1,256] name='n1807'
  %584 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %583, %w0): // (f32[1,8], i32[1,8]) name='n1809'
  %585 = GetItem(%584, 1): // i32[1,8] name='n1811'
  %586 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 37, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %585): // U8[14188544] name='n1815'
  %587 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 37, Preactivated: True, %resident_base, %586, %layer_desc, %expert_offsets, %585, %580): // f32[1,8,512] name='n1817'
  %588 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 37, %resident_base, %586, %layer_desc, %expert_offsets, %585, %587): // f32[8,2048] name='n1818'
  %589 = GetItem(%578, 2): // f32[1,4] name='layer_37_2'
  %590 = GetItem(%584, 0): // f32[1,8] name='n1814'
  %591 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %579, %580, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0650', Output: 'w_model_language_model_layers_37_mlp_shared_expert_gate_weight'), %582, %588, %589, %590): // f32[1,8192] name='n1835'
  %592 = GetItem(%578, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_37_3'
  %593 = Call(Callee: 'decode_linear', %591, %592, const(i32[] : 29), ConstAssetRef(bf16[8192,1,4], Recipe: 'constant_recipe_0654', Output: 'w_model_language_model_layers_38_linear_attn_conv1d_weight'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0655', Output: 'w_model_language_model_layers_38_linear_attn_A_log'), ConstAssetRef(bf16[32], Recipe: 'constant_recipe_0656', Output: 'w_model_language_model_layers_38_linear_attn_dt_bias'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0657', Output: 'w_model_language_model_layers_38_linear_attn_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0658', Output: 'model.language_model.layers.38.linear_attn.out_proj.weight.q6_k'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0659', Output: 'w_model_language_model_layers_38_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0660', Output: 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0660', Output: 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0661', Output: 'w_model_language_model_layers_38_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0662', Output: 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0662', Output: 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[12288,1680], Recipe: 'constant_recipe_0663', Output: 'model.language_model.layers.38.linear_attn.in_proj_qkvz.weight.q6_k'), ConstAssetRef(bf16[64,2048], Recipe: 'constant_recipe_0664', Output: 'model.language_model.layers.38.linear_attn.in_proj_ba.weight'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0665', Output: 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0665', Output: 'model.language_model.layers.38.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0666', Output: 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0666', Output: 'model.language_model.layers.38.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]}) !read_write<gated_delta_net_state> name='layer_38_call'
  %594 = GetItem(%593, 0): // f32[1,8192] name='layer_38_0'
  %595 = GetItem(%593, 1): // f32[1,2048] name='layer_38_1'
  %596 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %595, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0668', Output: 'model.language_model.layers.38.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_38_shared_gate_up'
  %597 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %596, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0669', Output: 'model.language_model.layers.38.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1846'
  %598 = nn.fp32_router_logits(%595, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0670', Output: 'w_model_language_model_layers_38_mlp_gate_weight')): // f32[1,256] name='n1848'
  %599 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %598, %w0): // (f32[1,8], i32[1,8]) name='n1850'
  %600 = GetItem(%599, 1): // i32[1,8] name='n1852'
  %601 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 38, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %600): // U8[14188544] name='n1856'
  %602 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 38, Preactivated: True, %resident_base, %601, %layer_desc, %expert_offsets, %600, %595): // f32[1,8,512] name='n1858'
  %603 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 38, %resident_base, %601, %layer_desc, %expert_offsets, %600, %602): // f32[8,2048] name='n1859'
  %604 = GetItem(%593, 2): // f32[1,4] name='layer_38_2'
  %605 = GetItem(%599, 0): // f32[1,8] name='n1855'
  %606 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %594, %595, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0667', Output: 'w_model_language_model_layers_38_mlp_shared_expert_gate_weight'), %597, %603, %604, %605): // f32[1,8192] name='n1876'
  %607 = GetItem(%548, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_35_3'
  %608 = GetItem(%548, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_35_4'
  %609 = Call(Callee: 'decode_qsa', %606, %607, const(i32[] : 9), %608, const(bool[] : True), %58, %59, ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0671', Output: 'w_model_language_model_layers_39_self_attn_q_norm_weight'), ConstAssetRef(bf16[256], Recipe: 'constant_recipe_0672', Output: 'w_model_language_model_layers_39_self_attn_k_norm_weight'), ConstAssetRef(U8[2048,3360], Recipe: 'constant_recipe_0673', Output: 'model.language_model.layers.39.self_attn.o_proj.weight.q6_k'), ConstAssetRef(bf16[640,2048], Recipe: 'constant_recipe_0674', Output: 'w_model_language_model_layers_39_self_attn_indexer_index_qk_proj_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0675', Output: 'w_model_language_model_layers_39_self_attn_indexer_q_layernorm_weight'), ConstAssetRef(bf16[128], Recipe: 'constant_recipe_0676', Output: 'w_model_language_model_layers_39_self_attn_indexer_k_layernorm_weight'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0677', Output: 'w_model_language_model_layers_39_attn_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0678', Output: 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0678', Output: 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0679', Output: 'w_model_language_model_layers_39_mlp_hyper_connection_hc_norm_weight'), ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0680', Output: 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0680', Output: 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight.scales'), ConstAssetRef(U8[9216,1680], Recipe: 'constant_recipe_0681', Output: 'model.language_model.layers.39.self_attn.qkv_proj.weight.q6_k'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0682', Output: 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0682', Output: 'model.language_model.layers.39.attn_hyper_connection.input_mix_weight_down_inject.weight.scales'), ConstAssetRef(U8[260,8192], Recipe: 'constant_recipe_0683', Output: 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down_inject.weight.codes'), ConstAssetRef(f16[260,256], Recipe: 'constant_recipe_0683', Output: 'model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down_inject.weight.scales')): // (f32[1,8192], f32[1,2048], f32[1,4], &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_39_call'
  %610 = GetItem(%609, 0): // f32[1,8192] name='layer_39_0'
  %611 = GetItem(%609, 1): // f32[1,2048] name='layer_39_1'
  %612 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', PairedSwiglu: True, WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %611, ConstAssetRef(U8[1024,1680], Recipe: 'constant_recipe_0686', Output: 'model.language_model.layers.39.mlp.shared_expert.gate_up_proj.weight.q6_k'), ConstAssetRef(f32[1024,8], Recipe: 'constant_recipe_0018', Output: 'n185')): // f32[1,512] name='layer_39_shared_gate_up'
  %613 = Math.BlockScaledMatMul(ActivationQuantization: 'ggml_q8_1', WeightBlockK: 256, WeightBlockN: 1, WeightEncoding: 'Q6_K', %612, ConstAssetRef(U8[2048,420], Recipe: 'constant_recipe_0687', Output: 'model.language_model.layers.39.mlp.shared_expert.down_proj.weight.q6_k'), ConstAssetRef(f32[2048,2], Recipe: 'constant_recipe_0020', Output: 'n186')): // f32[1,2048] name='n1893'
  %614 = nn.fp32_router_logits(%611, ConstAssetRef(bf16[256,2048], Recipe: 'constant_recipe_0688', Output: 'w_model_language_model_layers_39_mlp_gate_weight')): // f32[1,256] name='n1895'
  %615 = NN.StagedRouting(Axis: -1, IndexDtype: 'int32', K: 8, Normalize: True, Scaling: 1.0, Scoring: 'softmax', %614, %w0): // (f32[1,8], i32[1,8]) name='n1897'
  %616 = GetItem(%615, 1): // i32[1,8] name='n1899'
  %617 = nn.routed_experts_gather(DownWeightEncoding: 'NVFP4', GateWeightEncoding: 'NVFP4', HiddenDim: 2048, IntermediateDim: 512, LayerId: 39, StageSlotBytes: 1773568, %cold_mapped_base, %layer_desc, %expert_offsets, %616): // U8[14188544] name='n1903'
  %618 = nn.routed_experts_nvfp4_gate_up(IntermediateDim: 512, LayerId: 39, Preactivated: True, %resident_base, %617, %layer_desc, %expert_offsets, %616, %611): // f32[1,8,512] name='n1905'
  %619 = nn.routed_experts_nvfp4_down(HiddenDim: 2048, LayerId: 39, %resident_base, %617, %layer_desc, %expert_offsets, %616, %618): // f32[8,2048] name='n1906'
  %620 = GetItem(%609, 2): // f32[1,4] name='layer_39_2'
  %621 = GetItem(%615, 0): // f32[1,8] name='n1902'
  %622 = NN.GatedResidualInject(ApplyInjectScale: False, GateReduction: 'sum', InjectOffset: 0, InjectPostScale: 2.0, InjectPreScale: 0.25, %610, %611, ConstAssetRef(bf16[1,2048], Recipe: 'constant_recipe_0685', Output: 'w_model_language_model_layers_39_mlp_shared_expert_gate_weight'), %613, %619, %620, %621): // f32[1,8192] name='n1923'
  %623 = NN.HcPreNorm(Epsilon: 1e-06, HcCount: 4, OutputDtype: 'float32', WeightBias: 1.0, %622, %w0, ConstAssetRef(bf16[8192], Recipe: 'constant_recipe_0689', Output: 'w_model_language_model_hyper_connection_mixer_hc_norm_weight')): // f32[1,8192] name='n1936'
  %624 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %623, ConstAssetRef(U8[256,8192], Recipe: 'constant_recipe_0690', Output: 'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight.codes'), ConstAssetRef(f16[256,256], Recipe: 'constant_recipe_0690', Output: 'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight.scales')): // f32[1,256] name='hyper_connection_mixer_down'
  %625 = NN.HcPreDownGate(DownScale: 0.25, InjectInScale: 0.25, InjectOutScale: 2.0, UpRank: 256, %624): // f32[1,256] name='n1939'
  %626 = Math.BlockScaledMatMul(ActivationQuantization: 'none', WeightBlockK: 32, WeightBlockN: 1, %625, ConstAssetRef(U8[8192,256], Recipe: 'constant_recipe_0691', Output: 'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight.codes'), ConstAssetRef(f16[8192,8], Recipe: 'constant_recipe_0691', Output: 'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight.scales')): // f32[1,8192] name='hyper_connection_mixer_up'
  %627 = NN.HcPreCollapse(HcCount: 4, StreamScale: 0.25, %623, %626): // f32[1,2048] name='n1946'
  %628 = Math.BlockScaledMatMul(ActivationQuantization: 'none', Int8PlaneScreen: True, OutputDataType: 'float32', WeightBlockK: 32, WeightBlockN: 1, %627, ConstAssetRef(U8[248320,2048], Recipe: 'constant_recipe_0692', Output: 'lm_head.weight.codes'), ConstAssetRef(f16[248320,64], Recipe: 'constant_recipe_0692', Output: 'lm_head.weight.scales')): // f32[1,248320] name='logits'
  %629 = NN.GreedySample(%628): // i32[1] name='next_token'
  %630 = GetItem(%593, 3): // &qwen3_5_gated_delta_net_state{convolution: f32<8>[30,1024,3], recurrent: f32<4>[30,32,128,32]} name='layer_38_3'
  %631 = GetItem(%609, 3): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,2,32], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_39_3'
  %632 = GetItem(%609, 4): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,10,2,256,1,16], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_39_4'
  %633 = GetItem(%26, 1): // f32[9,8192] name='layer_1_ple_conv_1'
  return (%628, %629, %630, %631, %632, %633)
}

// selections
select distribution.decode_linear_qkvz = distribution.decode_linear_qkvz.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n33 = distribution.n33.operation_type_inference_sbp.mesh_x_1_b.in_d_b_b_b.out_d_b_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.decode_linear_convolution = distribution.decode_linear_convolution.broadcast_replicated.mesh_x_1_b.in_d_b_b__ref_qwen3_5_gated_delta_net_state__d_b_b_b.out_tuple_d_b_b__ref_qwen3_5_gated_delta_net_state // kind=distribution, origin=ortools-cp-sat
select distribution.decode_linear_recurrent = distribution.decode_linear_recurrent.broadcast_replicated.mesh_x_1_b.in_ref_qwen3_5_gated_delta_net_state__d_b_b__d_b_b__d_b_b__d_b_b__d_b_b__d_b__d_b__d_b.out_tuple_d_b_b__ref_qwen3_5_gated_delta_net_state // kind=distribution, origin=ortools-cp-sat
select distribution.decode_qsa_qkv.packed = distribution.decode_qsa_qkv.packed.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_0_shared_gate_up = distribution.layer_0_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n187 = distribution.n187.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_1_shared_gate_up = distribution.layer_1_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n275 = distribution.n275.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_2_shared_gate_up = distribution.layer_2_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n316 = distribution.n316.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_3_shared_gate_up = distribution.layer_3_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n363 = distribution.n363.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_4_shared_gate_up = distribution.layer_4_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n404 = distribution.n404.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_5_shared_gate_up = distribution.layer_5_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n445 = distribution.n445.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_6_shared_gate_up = distribution.layer_6_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n486 = distribution.n486.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_7_shared_gate_up = distribution.layer_7_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n533 = distribution.n533.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_8_shared_gate_up = distribution.layer_8_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n574 = distribution.n574.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_9_shared_gate_up = distribution.layer_9_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n615 = distribution.n615.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_10_shared_gate_up = distribution.layer_10_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n656 = distribution.n656.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_11_shared_gate_up = distribution.layer_11_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n703 = distribution.n703.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_12_shared_gate_up = distribution.layer_12_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n744 = distribution.n744.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_13_shared_gate_up = distribution.layer_13_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n785 = distribution.n785.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_14_shared_gate_up = distribution.layer_14_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n826 = distribution.n826.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_15_shared_gate_up = distribution.layer_15_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n873 = distribution.n873.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_16_shared_gate_up = distribution.layer_16_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n914 = distribution.n914.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_17_shared_gate_up = distribution.layer_17_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n955 = distribution.n955.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_18_shared_gate_up = distribution.layer_18_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n996 = distribution.n996.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_19_shared_gate_up = distribution.layer_19_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1043 = distribution.n1043.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_20_shared_gate_up = distribution.layer_20_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1084 = distribution.n1084.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_21_shared_gate_up = distribution.layer_21_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1125 = distribution.n1125.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_22_shared_gate_up = distribution.layer_22_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1166 = distribution.n1166.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_23_shared_gate_up = distribution.layer_23_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1213 = distribution.n1213.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_24_shared_gate_up = distribution.layer_24_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1254 = distribution.n1254.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_25_shared_gate_up = distribution.layer_25_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1295 = distribution.n1295.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_26_shared_gate_up = distribution.layer_26_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1336 = distribution.n1336.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_27_shared_gate_up = distribution.layer_27_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1383 = distribution.n1383.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_28_shared_gate_up = distribution.layer_28_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1424 = distribution.n1424.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_29_shared_gate_up = distribution.layer_29_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1465 = distribution.n1465.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_30_shared_gate_up = distribution.layer_30_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1506 = distribution.n1506.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_31_shared_gate_up = distribution.layer_31_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1553 = distribution.n1553.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_32_shared_gate_up = distribution.layer_32_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1594 = distribution.n1594.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_33_shared_gate_up = distribution.layer_33_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1635 = distribution.n1635.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_34_shared_gate_up = distribution.layer_34_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1676 = distribution.n1676.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_35_shared_gate_up = distribution.layer_35_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1723 = distribution.n1723.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_36_shared_gate_up = distribution.layer_36_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1764 = distribution.n1764.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_37_shared_gate_up = distribution.layer_37_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1805 = distribution.n1805.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_38_shared_gate_up = distribution.layer_38_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1846 = distribution.n1846.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.decode_linear_attention_output = distribution.decode_linear_attention_output.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.decode_qsa_attention_output = distribution.decode_qsa_attention_output.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.layer_39_shared_gate_up = distribution.layer_39_shared_gate_up.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
select distribution.n1893 = distribution.n1893.broadcast_replicated.mesh_x_1_b.in_d_b_b__d_b_b__d_b_b.out_d_b_b // kind=distribution, origin=ortools-cp-sat
