// FlagMega high_level stage=distributed semantic_hash=0fa419665775bb157603f217db36ce72d9656298128eda6b1338e71c26875abf
%main = fn(%obs_history: f32[1,225], %obs: f32[1,45]): // (f32[1,225], f32[1,45]) -> ({f32[1,12], (B,B), [1,12], })
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0000 // fingerprint=0f8d1f890420038ee17aaf87a1b83acb58f917c7d54668f938c3c55459107d83
    {
      yield (WeightRef(f32[128,225], 'enc_fc1.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0001 // fingerprint=f9d9641a49ce2d974c7f05b2a6c1044ef6d075a1b1afc62f36853b08b1c5dfbb
    {
      yield (WeightRef(f32[1,128], 'enc_fc1.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0002 // fingerprint=1d2267b31d78185dacf98b97786209fc982996cbde921db98f394c1077f96e1e
    {
      yield (WeightRef(f32[64,128], 'enc_fc2.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0003 // fingerprint=d9a06ba46cc9c2f9f7f388ed54e1c5de1d73027012271ce4e77ac1c691ae114f
    {
      yield (WeightRef(f32[1,64], 'enc_fc2.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0004 // fingerprint=c80a5943accf26499bdf9549a410c0123c86054a34bb97691897300b76fa605c
    {
      yield (WeightRef(f32[19,64], 'enc_head.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0005 // fingerprint=a750518cbb0d419a6a126f623f9e5f05832a28479aa06845e15ba1ea914bfed0
    {
      yield (WeightRef(f32[1,19], 'enc_head.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0006 // fingerprint=dfbef1f0cc7daff550c72f6286ee427d5d9e1ea74e5858feef47fe1d6cc98ed8
    {
      yield (WeightRef(f32[512,64], 'act_fc1.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0007 // fingerprint=43b41daa48226e4ef329882467a7d25f022947c99606c32be0c49c00e3799d5f
    {
      yield (WeightRef(f32[1,512], 'act_fc1.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0008 // fingerprint=569f4d320f2a0ace7cf2db9015aca6af62dc6e8094182f8a84b95671e61546db
    {
      yield (WeightRef(f32[256,512], 'act_fc2.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0009 // fingerprint=f3f6d90e4c14a4563c2e18ad0aa5f66ef2d3ed93cb0ec4575f792e3dce0d3a65
    {
      yield (WeightRef(f32[1,256], 'act_fc2.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0010 // fingerprint=94ea69eb1708d7a2240e07e33ac09707b43f8d043b1686cd4e5814229cb74245
    {
      yield (WeightRef(f32[128,256], 'act_fc3.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0011 // fingerprint=1e429f10a3ddd26d3141e0305b0e3966b2257848ef28447aafd8dc69e6e66617
    {
      yield (WeightRef(f32[1,128], 'act_fc3.bias', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0012 // fingerprint=2cc4b6c28fe2044cc989bc9350579306589161b840b22c921b4018bc3ab00011
    {
      yield (WeightRef(f32[12,128], 'act_out.weight', Source: 'safetensors'))
    }
    constant_recipe constant_recipe_0013 // fingerprint=e05bed5943ce9b4f6dfed9fbd74b2f2f1311903f7d40c030ab43456277b44a6a
    {
      yield (WeightRef(f32[1,12], 'act_out.bias', Source: 'safetensors'))
    }
    %w0  = Distributed.ShardedView(NewType: f32[128,225], (B,B), [x:1], Partial: , ConstAssetRef(f32[128,225], Recipe: 'constant_recipe_0000', Output: 'enc_fc1.weight')): // {f32[128,225], (B,B), [128,225], } name='enc_fc1.weight.reshard2'
    %w1  = Distributed.ShardedView(NewType: f32[1,128], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,128], Recipe: 'constant_recipe_0001', Output: 'enc_fc1.bias')): // {f32[1,128], (B,B), [1,128], } name='enc_fc1.bias.reshard3'
    %w2  = Distributed.ShardedView(NewType: f32[64,128], (B,B), [x:1], Partial: , ConstAssetRef(f32[64,128], Recipe: 'constant_recipe_0002', Output: 'enc_fc2.weight')): // {f32[64,128], (B,B), [64,128], } name='enc_fc2.weight.reshard4'
    %w3  = Distributed.ShardedView(NewType: f32[1,64], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,64], Recipe: 'constant_recipe_0003', Output: 'enc_fc2.bias')): // {f32[1,64], (B,B), [1,64], } name='enc_fc2.bias.reshard5'
    %w4  = Distributed.ShardedView(NewType: f32[19,64], (B,B), [x:1], Partial: , ConstAssetRef(f32[19,64], Recipe: 'constant_recipe_0004', Output: 'enc_head.weight')): // {f32[19,64], (B,B), [19,64], } name='enc_head.weight.reshard6'
    %w5  = Distributed.ShardedView(NewType: f32[1,19], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,19], Recipe: 'constant_recipe_0005', Output: 'enc_head.bias')): // {f32[1,19], (B,B), [1,19], } name='enc_head.bias.reshard7'
    %w6  = Distributed.ShardedView(NewType: f32[512,64], (B,B), [x:1], Partial: , ConstAssetRef(f32[512,64], Recipe: 'constant_recipe_0006', Output: 'act_fc1.weight')): // {f32[512,64], (B,B), [512,64], } name='act_fc1.weight.reshard9'
    %w7  = Distributed.ShardedView(NewType: f32[1,512], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,512], Recipe: 'constant_recipe_0007', Output: 'act_fc1.bias')): // {f32[1,512], (B,B), [1,512], } name='act_fc1.bias.reshard10'
    %w8  = Distributed.ShardedView(NewType: f32[256,512], (B,B), [x:1], Partial: , ConstAssetRef(f32[256,512], Recipe: 'constant_recipe_0008', Output: 'act_fc2.weight')): // {f32[256,512], (B,B), [256,512], } name='act_fc2.weight.reshard11'
    %w9  = Distributed.ShardedView(NewType: f32[1,256], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,256], Recipe: 'constant_recipe_0009', Output: 'act_fc2.bias')): // {f32[1,256], (B,B), [1,256], } name='act_fc2.bias.reshard12'
    %w10 = Distributed.ShardedView(NewType: f32[128,256], (B,B), [x:1], Partial: , ConstAssetRef(f32[128,256], Recipe: 'constant_recipe_0010', Output: 'act_fc3.weight')): // {f32[128,256], (B,B), [128,256], } name='act_fc3.weight.reshard13'
    %w11 = Distributed.ShardedView(NewType: f32[1,128], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,128], Recipe: 'constant_recipe_0011', Output: 'act_fc3.bias')): // {f32[1,128], (B,B), [1,128], } name='act_fc3.bias.reshard14'
    %w12 = Distributed.ShardedView(NewType: f32[12,128], (B,B), [x:1], Partial: , ConstAssetRef(f32[12,128], Recipe: 'constant_recipe_0012', Output: 'act_out.weight')): // {f32[12,128], (B,B), [12,128], } name='act_out.weight.reshard15'
    %w13 = Distributed.ShardedView(NewType: f32[1,12], (B,B), [x:1], Partial: , ConstAssetRef(f32[1,12], Recipe: 'constant_recipe_0013', Output: 'act_out.bias')): // {f32[1,12], (B,B), [1,12], } name='act_out.bias.reshard16'
  }
  // compute
  %0  = Distributed.ShardedView(NewType: f32[1,225], (B,B), [x:1], Partial: , %obs_history): // {f32[1,225], (B,B), [1,225], } name='obs_history.reshard1'
  %1  = Math.MatMul(TransposeA: False, TransposeB: True, %0, %w0): // {f32[1,128], (B,B), [1,128], } name='enc_fc1.matmul'
  %2  = Math.Add(%1, %w1): // {f32[1,128], (B,B), [1,128], } name='enc_fc1.add'
  %3  = NN.Elu(%2): // {f32[1,128], (B,B), [1,128], } name='enc_fc1.elu'
  %4  = Math.MatMul(TransposeA: False, TransposeB: True, %3, %w2): // {f32[1,64], (B,B), [1,64], } name='enc_fc2.matmul'
  %5  = Math.Add(%4, %w3): // {f32[1,64], (B,B), [1,64], } name='enc_fc2.add'
  %6  = NN.Elu(%5): // {f32[1,64], (B,B), [1,64], } name='enc_fc2.elu'
  %7  = Math.MatMul(TransposeA: False, TransposeB: True, %6, %w4): // {f32[1,19], (B,B), [1,19], } name='enc_head.matmul'
  %8  = Math.Add(%7, %w5): // {f32[1,19], (B,B), [1,19], } name='enc_head.add'
  %9  = Distributed.ShardedView(NewType: f32[1,45], (B,B), [x:1], Partial: , %obs): // {f32[1,45], (B,B), [1,45], } name='obs.reshard8'
  %10 = Tensors.Concat(Axis: -1, %8, %9): // {f32[1,64], (B,B), [1,64], } name='actor_in'
  %11 = Math.MatMul(TransposeA: False, TransposeB: True, %10, %w6): // {f32[1,512], (B,B), [1,512], } name='act_fc1.matmul'
  %12 = Math.Add(%11, %w7): // {f32[1,512], (B,B), [1,512], } name='act_fc1.add'
  %13 = NN.Elu(%12): // {f32[1,512], (B,B), [1,512], } name='act_fc1.elu'
  %14 = Math.MatMul(TransposeA: False, TransposeB: True, %13, %w8): // {f32[1,256], (B,B), [1,256], } name='act_fc2.matmul'
  %15 = Math.Add(%14, %w9): // {f32[1,256], (B,B), [1,256], } name='act_fc2.add'
  %16 = NN.Elu(%15): // {f32[1,256], (B,B), [1,256], } name='act_fc2.elu'
  %17 = Math.MatMul(TransposeA: False, TransposeB: True, %16, %w10): // {f32[1,128], (B,B), [1,128], } name='act_fc3.matmul'
  %18 = Math.Add(%17, %w11): // {f32[1,128], (B,B), [1,128], } name='act_fc3.add'
  %19 = NN.Elu(%18): // {f32[1,128], (B,B), [1,128], } name='act_fc3.elu'
  %20 = Math.MatMul(TransposeA: False, TransposeB: True, %19, %w12): // {f32[1,12], (B,B), [1,12], } name='act_out.matmul'
  %21 = Math.Add(%20, %w13): // {f32[1,12], (B,B), [1,12], } name='act_out.add'
  return (%21)
}
