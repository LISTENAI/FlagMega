// FlagMega high_level stage=distributed semantic_hash=3c298c4f4f9ef04094a60f35aa6db38eafd88daa285c4df3245d97eb57aac635
%main = fn(%input_ids: i32[1], %paged_attention_kv_cache: &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}): // (i32[1], &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) -> ({f32[1,128256], (B,B), [1,128256], }, {i32[1], (B), [1], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    constant_recipe constant_recipe_0000 // fingerprint=8b9532113f2c83dd92ae65d3438c30f58301c460b180e5454cd40d1072bdba74
    {
      yield (WeightRef(bf16[128256,2048], 'embed_tokens.weight', Source: 'model.safetensors', Key: 'model.embed_tokens.weight'))
    }
    constant_recipe constant_recipe_0001 // fingerprint=3eef90bcc99a4ca03a00a4d83125bb221c4963ad82177f642713545e56f714ce
    {
      yield (WeightRef(bf16[2048], 'layers.0.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.0.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0002 // fingerprint=0b8cb0b31ba0e4fd200ed215f8096b2abaf47f1ad1dabbb3ec37a657001a5a8f
    {
      yield (WeightRef(bf16[2048,2048], 'layers.0.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0003 // fingerprint=ab280e22f655b92eae92cfe9a6cbeb3194704754fb471ee10135a787843c0751
    {
      yield (WeightRef(bf16[512,2048], 'layers.0.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0004 // fingerprint=70c09a791cbdd60d90fb8d8bb62573fcddbfae751fd7353f6616233b35316b93
    {
      yield (WeightRef(bf16[512,2048], 'layers.0.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0005 // fingerprint=96807f2dde5c230ff5480770089f642ef161fcc0ad16372309e8768342b70f49
    {
      yield (WeightRef(bf16[2048,2048], 'layers.0.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0006 // fingerprint=baea9950def4ebb58b77e63266c64f2027fa9c2c298f8c8ee6b141481ef5ec98
    {
      yield (WeightRef(bf16[2048], 'layers.0.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.0.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0007 // fingerprint=d33a7b4e45b4cc3e033ff4869a966cab6696904b7db1bbe17dc2b62f297edab5
    {
      yield (WeightRef(bf16[8192,2048], 'layers.0.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0008 // fingerprint=2c5d382530fbd8fe94ad9edcad6f0e4834195e370342b78d6b72df57b0369738
    {
      yield (WeightRef(bf16[8192,2048], 'layers.0.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0009 // fingerprint=3650f373ddd13a5ccefe3a46544dcfd9e077458e63bfb702a3cc70a6cbf0b2eb
    {
      yield (WeightRef(bf16[2048,8192], 'layers.0.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.0.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0010 // fingerprint=1dcbba06a869ee590305cc12b2162ac047dcc274b9410a5e9797d6dedc2ea0cb
    {
      yield (WeightRef(bf16[2048], 'layers.1.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.1.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0011 // fingerprint=183bc003d48f437ed00ab8b6e15d16e9c716282104720c93c5761007facd7e65
    {
      yield (WeightRef(bf16[2048,2048], 'layers.1.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0012 // fingerprint=4a0455c294e24755a84af713f479f73247eef75910f5b792f7dc5007688b9aba
    {
      yield (WeightRef(bf16[512,2048], 'layers.1.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0013 // fingerprint=de29f8f2a42b3af37437c773e78ca28edaec8030537d0792b673840f0c61e93c
    {
      yield (WeightRef(bf16[512,2048], 'layers.1.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0014 // fingerprint=a0b9055ea9bedf4ffb96aa5a9058585c4e2618931d92cb555152c2bcade4159c
    {
      yield (WeightRef(bf16[2048,2048], 'layers.1.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0015 // fingerprint=228dba3530be7005803389703898b0c0b6a07002a51e94cc11fab3359ff87a23
    {
      yield (WeightRef(bf16[2048], 'layers.1.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.1.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0016 // fingerprint=f7506a3eda3fd7c4872a3329b5ec552588631e666060191bbc8b8f1c52b24e45
    {
      yield (WeightRef(bf16[8192,2048], 'layers.1.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0017 // fingerprint=a8d4267996c782d47de8431d931da068153325d0af86c1809d555a1cfe9576fb
    {
      yield (WeightRef(bf16[8192,2048], 'layers.1.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0018 // fingerprint=bd468261429024b624a8de3a2d4a89abedbced7a28562ac720d019f582d6d584
    {
      yield (WeightRef(bf16[2048,8192], 'layers.1.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.1.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0019 // fingerprint=9d0c67ba9c7dec72ba071d0fbfae83bb6f14b91dd5f7f539875b62b4e6830b26
    {
      yield (WeightRef(bf16[2048], 'layers.2.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.2.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0020 // fingerprint=24596b6c690d28b320dce5a94b85360f43342ebd955d63ecf037c4144665f7f2
    {
      yield (WeightRef(bf16[2048,2048], 'layers.2.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0021 // fingerprint=fdd160cc37f40631e142775c47a93501e8cb1f7d0e0d17cea8e969ec6c1696b0
    {
      yield (WeightRef(bf16[512,2048], 'layers.2.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0022 // fingerprint=a6fa1da81401696ebd91acbd4c1d642720cbf22df5731965386c37ded1119b6d
    {
      yield (WeightRef(bf16[512,2048], 'layers.2.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0023 // fingerprint=cae5bd4950bdfdedb21231709cb7526a177e6ea4a19162f24f8ed7a639ff7951
    {
      yield (WeightRef(bf16[2048,2048], 'layers.2.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0024 // fingerprint=891b239bd0e1fbe8225fb8abede65375a78998a0e4f3720766f04756c934fa6e
    {
      yield (WeightRef(bf16[2048], 'layers.2.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.2.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0025 // fingerprint=7745bbe93ba5a39cc0a2332da1741273f5e297f69607d60195e6859815d6656a
    {
      yield (WeightRef(bf16[8192,2048], 'layers.2.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0026 // fingerprint=336c88349badb28ecf3dd7346c41363f55ef409419acf7ebf55957ea570d2e4b
    {
      yield (WeightRef(bf16[8192,2048], 'layers.2.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0027 // fingerprint=8d6b2c7aa32d636f83e9cc5dca62858e0c9328f90758af80cc3f9b20b46d3157
    {
      yield (WeightRef(bf16[2048,8192], 'layers.2.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.2.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0028 // fingerprint=b9e53ecc6703de41782443b5baea50401535463fb776cab5675df1b36cae41e6
    {
      yield (WeightRef(bf16[2048], 'layers.3.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.3.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0029 // fingerprint=d1039d4e188d577c88d17155eb1d0c7f0760281498fbb7e8e8661c1916e679d1
    {
      yield (WeightRef(bf16[2048,2048], 'layers.3.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0030 // fingerprint=4c0c75568dfdac0b23cbec2490fccfe650c0cb3eb6ee02a914656bf49c57e426
    {
      yield (WeightRef(bf16[512,2048], 'layers.3.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0031 // fingerprint=322bbc6649e44d887d6a13f67bbb6a3e72ee71fa733de0998a0bbf6417f039ae
    {
      yield (WeightRef(bf16[512,2048], 'layers.3.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0032 // fingerprint=ce6a689348475c316d72b85150c57df761acfd2f7236e8f73a4bf4ea02cf41e7
    {
      yield (WeightRef(bf16[2048,2048], 'layers.3.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0033 // fingerprint=78b207dc39e4d8df1bb5dcf7f75f7aa4575263b0c7556c2f08a876711db5e538
    {
      yield (WeightRef(bf16[2048], 'layers.3.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.3.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0034 // fingerprint=c886ee489bbdafa87c55f1f2fe9407f94d637900246eb13d792794af6371dbe4
    {
      yield (WeightRef(bf16[8192,2048], 'layers.3.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0035 // fingerprint=d1adcdb052972cecad297fab77b390338489f21283dcfe93b4bc0d703ab1636c
    {
      yield (WeightRef(bf16[8192,2048], 'layers.3.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0036 // fingerprint=fbe91539d7aa56c1f2a81331d622aa3ae1a6fe7c2bbdaafa0bd7de8ec0eee288
    {
      yield (WeightRef(bf16[2048,8192], 'layers.3.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.3.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0037 // fingerprint=6db8d0c77d0bcdd3c3dc88aaae3b96b683f34d871d496e304237e022839e092b
    {
      yield (WeightRef(bf16[2048], 'layers.4.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.4.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0038 // fingerprint=15ee7b96d9f70d1d54e66ca0f8bab0a432c8d026f6501d4b75e07db170bd776c
    {
      yield (WeightRef(bf16[2048,2048], 'layers.4.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0039 // fingerprint=d293572e4143c12862604b6fecc912d5b2f49867350432decf1f693d090a81ce
    {
      yield (WeightRef(bf16[512,2048], 'layers.4.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0040 // fingerprint=7bc6578ea09898fde10083dac062393b0f93f34559305f2ce2acccb8d67a0972
    {
      yield (WeightRef(bf16[512,2048], 'layers.4.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0041 // fingerprint=286de422e807a13e5712bd79fb95f919d16ba597f490801ddac85ad5f97a6964
    {
      yield (WeightRef(bf16[2048,2048], 'layers.4.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0042 // fingerprint=70c85f911b03d9e672408cd0d907f222ca588c98800533e2539fd3b0d9285338
    {
      yield (WeightRef(bf16[2048], 'layers.4.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.4.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0043 // fingerprint=089cc225f9ea089de26dc53b10e7414e954c76e8561b2b2ebdee45832dafa1c5
    {
      yield (WeightRef(bf16[8192,2048], 'layers.4.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0044 // fingerprint=911cd278df8862620c3e7afea62907bc80bc7dbad317f874a4d958c897f6e158
    {
      yield (WeightRef(bf16[8192,2048], 'layers.4.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0045 // fingerprint=875096fa37ecfd9f39369dd17e137c3b3124e864b6932f2e243cbe4d55de623b
    {
      yield (WeightRef(bf16[2048,8192], 'layers.4.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.4.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0046 // fingerprint=e7609dd22bb4370d054c23a9edc4ccc1ec22c086558be77aba596c2e16649950
    {
      yield (WeightRef(bf16[2048], 'layers.5.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.5.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0047 // fingerprint=c08c7548033d730835a073086aeb4630c8cc5abad636214a60d3890948f44e7b
    {
      yield (WeightRef(bf16[2048,2048], 'layers.5.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0048 // fingerprint=0cd374543d31c9e21ae9f568787904692ab3a15ad46be068eb6335e071ceebe1
    {
      yield (WeightRef(bf16[512,2048], 'layers.5.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0049 // fingerprint=0b0388496ed57ee3a72442383304d18c43196dc85107925e7c3fc25da04806d2
    {
      yield (WeightRef(bf16[512,2048], 'layers.5.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0050 // fingerprint=1b3037efba5b443e1a736c803d36e05dd51f5ab1c44e8cd4c664061137aad4ce
    {
      yield (WeightRef(bf16[2048,2048], 'layers.5.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0051 // fingerprint=e9864b88f99bc6990282811588be95dd9dd687072eb17a3149cd1291eaaead62
    {
      yield (WeightRef(bf16[2048], 'layers.5.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.5.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0052 // fingerprint=525c3a06d052dc9f8edc936fa88bcbd0d2aea54d821be203ca30209dd7fe34bd
    {
      yield (WeightRef(bf16[8192,2048], 'layers.5.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0053 // fingerprint=c671812b1690e99e0fbf26e13fa58ae4cce5eda617596ab506bafd77f606543c
    {
      yield (WeightRef(bf16[8192,2048], 'layers.5.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0054 // fingerprint=b965a3772d766ee7cca96eef56727778acad84b3a6dbc2811e263f3c0c989c9c
    {
      yield (WeightRef(bf16[2048,8192], 'layers.5.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.5.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0055 // fingerprint=e896f69d8bc9d50c2856ca9230ab7a4cf0ef61bbafaaad7b9638cf01d31fb9fa
    {
      yield (WeightRef(bf16[2048], 'layers.6.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.6.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0056 // fingerprint=9680b548f4cf2c7ebee8228467175bbf9bc8a9a279e901c7032bec7900846770
    {
      yield (WeightRef(bf16[2048,2048], 'layers.6.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0057 // fingerprint=453b64be6afa08d600613b16e10dde4acf568bdf63b79336076e0ff5d5933929
    {
      yield (WeightRef(bf16[512,2048], 'layers.6.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0058 // fingerprint=e653520549655796cb34d120993ee74216ec5aea46a48fd66daa619aad8ad226
    {
      yield (WeightRef(bf16[512,2048], 'layers.6.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0059 // fingerprint=afb9bad2f3aac6d3f86e21d9e00b4e75925c1db2d70df64ccdcbad13698a3099
    {
      yield (WeightRef(bf16[2048,2048], 'layers.6.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0060 // fingerprint=d64e179c2b266a8d0a3a736cf8784f7d38861911e87634e767f3275eaa134da0
    {
      yield (WeightRef(bf16[2048], 'layers.6.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.6.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0061 // fingerprint=5c603cabe1eafb59e2a70dcdab30e520634c221a39fbd82463190736515518a9
    {
      yield (WeightRef(bf16[8192,2048], 'layers.6.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0062 // fingerprint=3f2fb2034599e2758f2be7950c27205e6d0d9b5d2e1082b07e6f8721c50294f9
    {
      yield (WeightRef(bf16[8192,2048], 'layers.6.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0063 // fingerprint=c2558826454085e26ed7c743ba63190f08eb0a0407bf84dce44378f2311bfdfb
    {
      yield (WeightRef(bf16[2048,8192], 'layers.6.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.6.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0064 // fingerprint=f70a8ab1d6f696460300a216f4395ee6d178e5cbab726b2fb2f5318196f78779
    {
      yield (WeightRef(bf16[2048], 'layers.7.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.7.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0065 // fingerprint=f266d70850554fb6c7714f47c1ac86f031b6f1a18aa219652b6af2686e3293d8
    {
      yield (WeightRef(bf16[2048,2048], 'layers.7.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0066 // fingerprint=de91e6ba09e7ff14a116a36fcadf31c3677e1c97d9ace98b473f42bdd51685f8
    {
      yield (WeightRef(bf16[512,2048], 'layers.7.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0067 // fingerprint=dec89d595ac61293252033ff997446c9e5c96a95517b565ab48fc17118ea339b
    {
      yield (WeightRef(bf16[512,2048], 'layers.7.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0068 // fingerprint=29195151bc8a9771f2f045e866b4059b2cc4561ae7286ae88cb4a990df50d53c
    {
      yield (WeightRef(bf16[2048,2048], 'layers.7.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0069 // fingerprint=3199d00dabf075a833c3da307164a12dbec66c36a7057fb772693e5e35d78264
    {
      yield (WeightRef(bf16[2048], 'layers.7.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.7.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0070 // fingerprint=3cb082fe9da25d81939c8dead6097b424dfd2a0fd45c3cc5007fb9f65e171760
    {
      yield (WeightRef(bf16[8192,2048], 'layers.7.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0071 // fingerprint=9f6213fa1d31e33241a54ef06149b1949962367c54496bc341e8ff010b64659c
    {
      yield (WeightRef(bf16[8192,2048], 'layers.7.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0072 // fingerprint=f517552dd4300d133a42fe71ffc735953715464d3f34ba5536b60033fee31a4e
    {
      yield (WeightRef(bf16[2048,8192], 'layers.7.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.7.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0073 // fingerprint=e18b0f368b5a6450bc268ed25ee538e3f9933bc7b66e188cf8f12c133b7a5396
    {
      yield (WeightRef(bf16[2048], 'layers.8.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.8.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0074 // fingerprint=34ea8ed5cbb2ee9fa611740d77423fedd133e59c446c0335f8d2326316150ef1
    {
      yield (WeightRef(bf16[2048,2048], 'layers.8.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0075 // fingerprint=922c92afd8415a9c12980521aa8124ebe837f4eb4911b1b566ba9e5e50352da1
    {
      yield (WeightRef(bf16[512,2048], 'layers.8.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0076 // fingerprint=41ce344c8c5a6e722d90e7b7ce1357ef6e76a248d47d65d37b6f5091b134f927
    {
      yield (WeightRef(bf16[512,2048], 'layers.8.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0077 // fingerprint=53a5881af575e59467d58e184915254b2e88facab2ff9f2904a776f24b89ddab
    {
      yield (WeightRef(bf16[2048,2048], 'layers.8.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0078 // fingerprint=957cdb61d66a66e29e355a76baeae7b0b333403cbf1d3b7fbcf1f0fdf354f027
    {
      yield (WeightRef(bf16[2048], 'layers.8.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.8.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0079 // fingerprint=4b8fb880e16a868a5c78b7725b3a0a1a3be6089553e16cc37159b88b181b6ca7
    {
      yield (WeightRef(bf16[8192,2048], 'layers.8.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0080 // fingerprint=cc2c4e80d575c04fd25e91b9c870e68ffe5e510ff3a0fc715a73fa2ea74c5e16
    {
      yield (WeightRef(bf16[8192,2048], 'layers.8.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0081 // fingerprint=d85ea7a6d0e3d67a457f7ee04e3e44e9e46d0f780de3161818182d72f6f0f604
    {
      yield (WeightRef(bf16[2048,8192], 'layers.8.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.8.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0082 // fingerprint=158ee49c57fcf1bbd5023bd31acff0a6408e55cb73dca5aa16b5f5be2433beb8
    {
      yield (WeightRef(bf16[2048], 'layers.9.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.9.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0083 // fingerprint=910abe96d91a41000da4c067e658a62a62c4c3f0e2b15c425f67acdaca27347e
    {
      yield (WeightRef(bf16[2048,2048], 'layers.9.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0084 // fingerprint=e2f8253227223e9632cc1b9bb8404994de974e626b522f1a600a1be81201108f
    {
      yield (WeightRef(bf16[512,2048], 'layers.9.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0085 // fingerprint=c8c2c91c0ef7f63f332a6b053d65d32bb84741cd91dcc5c414c6e86cc6c40b6d
    {
      yield (WeightRef(bf16[512,2048], 'layers.9.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0086 // fingerprint=a8a948bb3dca69d15967645741f8cf559e305bdba5e264249aeb94ea19c0fa8a
    {
      yield (WeightRef(bf16[2048,2048], 'layers.9.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0087 // fingerprint=f92fbda26077722787d61f0a5f000daaa01f5fb2be39091d139f426b73661ae2
    {
      yield (WeightRef(bf16[2048], 'layers.9.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.9.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0088 // fingerprint=a85f128af4660081bd4e80f460136b194651b3074ee30ea821c0aa146c9348fd
    {
      yield (WeightRef(bf16[8192,2048], 'layers.9.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0089 // fingerprint=024ec5ad1db38c860679ef035940c90fb0b7e9df95a01c98978c347b6b77d419
    {
      yield (WeightRef(bf16[8192,2048], 'layers.9.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0090 // fingerprint=3480ef4cba5645b61c8c6b771a3755b761a13649e177505050cd591a69542f4b
    {
      yield (WeightRef(bf16[2048,8192], 'layers.9.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.9.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0091 // fingerprint=dc44c808d68b6dfb55936a272b2fa50fea63cb99c02526e92aea619e0ef59d1a
    {
      yield (WeightRef(bf16[2048], 'layers.10.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.10.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0092 // fingerprint=a63e7ee01fa9ccfce1c12b4b85d6a972316218681ef6799f094028e950a74494
    {
      yield (WeightRef(bf16[2048,2048], 'layers.10.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0093 // fingerprint=7be3c26a00aea135861bc528aa820ae2a6078c54183695c9e008b8ffe9dc42ed
    {
      yield (WeightRef(bf16[512,2048], 'layers.10.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0094 // fingerprint=a4bdb1cfee0e4fd0e01a192100598d6a9261c9a13c3343fbc671756e0e87180c
    {
      yield (WeightRef(bf16[512,2048], 'layers.10.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0095 // fingerprint=dc14ee09a91b1fd5e602321bbc9f60106d626c7754cdec6b63b9c8b5c58a93a9
    {
      yield (WeightRef(bf16[2048,2048], 'layers.10.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0096 // fingerprint=b67a991c91094f5ca5140b48d93e73f6086e57fc1d133faa3063a32f3fcd4cd6
    {
      yield (WeightRef(bf16[2048], 'layers.10.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.10.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0097 // fingerprint=eb987d11c43df519b2a131b4135debf9e97e40d91c8fccf4d631c99f4155c04a
    {
      yield (WeightRef(bf16[8192,2048], 'layers.10.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0098 // fingerprint=70c72f14bb38b5ae66e6373e2b58bbcd33df6d9d3d2dd205bd6e9fd500626369
    {
      yield (WeightRef(bf16[8192,2048], 'layers.10.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0099 // fingerprint=855aae7ce1190156b5ca946b7b9243acc02f7d4d2b7a7d28fe8d75a1df84c4c9
    {
      yield (WeightRef(bf16[2048,8192], 'layers.10.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.10.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0100 // fingerprint=4c2d0aee27935980f89ed40fb959b92e7fa5fba5a66774b22a6efa34a05b98eb
    {
      yield (WeightRef(bf16[2048], 'layers.11.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.11.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0101 // fingerprint=81516b2fe3648a7bcb35c3a78175a56774e9f8891115e53936e526611b814e51
    {
      yield (WeightRef(bf16[2048,2048], 'layers.11.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0102 // fingerprint=415ba141a3b827b96328987b36929dff7b68c1782551de9ef8cec06b75bf13ed
    {
      yield (WeightRef(bf16[512,2048], 'layers.11.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0103 // fingerprint=632c510ff8c4304af5d767fe9b75a6bea49ba6e7d136fdb6dffb05440c73f2e1
    {
      yield (WeightRef(bf16[512,2048], 'layers.11.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0104 // fingerprint=a52db9656f174bddd14c9972fddf8c331d02cca97de4c6617d1b6e298f9a0e51
    {
      yield (WeightRef(bf16[2048,2048], 'layers.11.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0105 // fingerprint=74adea48609602583396244545517b2db0b243d1dcf7fea171f555a7705f4f5e
    {
      yield (WeightRef(bf16[2048], 'layers.11.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.11.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0106 // fingerprint=8f59535b4ae719d8e9d9154cecb524dde192dc2d1bee1ba960ba27d531c89c49
    {
      yield (WeightRef(bf16[8192,2048], 'layers.11.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0107 // fingerprint=fe714785aa92130283b177fb56229852a85c882534d111f7c889518b6db3174c
    {
      yield (WeightRef(bf16[8192,2048], 'layers.11.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0108 // fingerprint=5790581be5cf09450f62b109b0eb509ff3fee55518115a0154ece7ec2458506d
    {
      yield (WeightRef(bf16[2048,8192], 'layers.11.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.11.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0109 // fingerprint=405f0be286af154aa626ab053cbd3991e89ce484822cf25a6aa0b16b4997ddd9
    {
      yield (WeightRef(bf16[2048], 'layers.12.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.12.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0110 // fingerprint=e6811ea16423d24c37d67bb75c5793826efb6523539b676102b807b5418dce52
    {
      yield (WeightRef(bf16[2048,2048], 'layers.12.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0111 // fingerprint=0d421759f2ef285bed5b5debba64372ef2d943796a5c7932aba6d784e37a9c59
    {
      yield (WeightRef(bf16[512,2048], 'layers.12.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0112 // fingerprint=13419079c4612f7eb3a75fcc4ec0131ded95afa789c2f99fba462c030423918d
    {
      yield (WeightRef(bf16[512,2048], 'layers.12.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0113 // fingerprint=d1dd57683d54183c842d269f2df778b39b9ee64f4a94c9b0388d3ae607b05cf5
    {
      yield (WeightRef(bf16[2048,2048], 'layers.12.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0114 // fingerprint=3e4ae2c0e2227229511b5d90f99365b702f7b0bd879f8f451b8e1423dfc19ea0
    {
      yield (WeightRef(bf16[2048], 'layers.12.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.12.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0115 // fingerprint=ac7296d868fc115c74839a6ebe1d11b009c91e99d79246e23e4e33027fb415ce
    {
      yield (WeightRef(bf16[8192,2048], 'layers.12.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0116 // fingerprint=764a6006bfca28c9262f36985b5c598c30f8a109ec20afe93b4a46fea212ddcd
    {
      yield (WeightRef(bf16[8192,2048], 'layers.12.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0117 // fingerprint=d40b53c17a74b3f3308b135ae1afaa491c30013d18604b9428bb8a025c11c772
    {
      yield (WeightRef(bf16[2048,8192], 'layers.12.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.12.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0118 // fingerprint=f3191cdcb96f24521b8f7145f6df23450e50ca65872f176ec779d849883b397d
    {
      yield (WeightRef(bf16[2048], 'layers.13.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.13.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0119 // fingerprint=2e954faae3acb09a7d8232d3a49e9e365e9fd49ee898222986a5ecd9ea5764df
    {
      yield (WeightRef(bf16[2048,2048], 'layers.13.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0120 // fingerprint=8afd8e86ead638aa20a866173ade4681d962a3cf868d25ee3aab80a266932300
    {
      yield (WeightRef(bf16[512,2048], 'layers.13.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0121 // fingerprint=f6b73fa3b5212b24ea030d2c7578e90faf035a9816e9a7b4edf5bafc922ff670
    {
      yield (WeightRef(bf16[512,2048], 'layers.13.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0122 // fingerprint=b7cda4a086abcc22b43399cdabb68c3b4564a18f8c2316d69b17393b334cb053
    {
      yield (WeightRef(bf16[2048,2048], 'layers.13.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0123 // fingerprint=9cdcdc3f1e5aa88b12d606639909b71fe79b68b940702bc40c243923ad4da650
    {
      yield (WeightRef(bf16[2048], 'layers.13.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.13.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0124 // fingerprint=b2eded8620af2f253d724794fd575092cc8e66cfd158128ea7a5612bbdaae13a
    {
      yield (WeightRef(bf16[8192,2048], 'layers.13.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0125 // fingerprint=4f20332c80b8deaa5ca6a1ddc9c530639e0e59e4353a060db1574072b087126d
    {
      yield (WeightRef(bf16[8192,2048], 'layers.13.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0126 // fingerprint=0818c7c4469ec271b70a22143787fc9953492dd26668a34696585694df849ee2
    {
      yield (WeightRef(bf16[2048,8192], 'layers.13.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.13.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0127 // fingerprint=44e504d6fdede2fd72995bd3e931657a7e4b4aaa40a4336fb47b05a216aeff0e
    {
      yield (WeightRef(bf16[2048], 'layers.14.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.14.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0128 // fingerprint=b126221d738486e72a6a257f355f44714837ed7d0a6c6bc8d418d4a27cae204c
    {
      yield (WeightRef(bf16[2048,2048], 'layers.14.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0129 // fingerprint=8142e089ce03e846b539809c48ffe0b0f8bc954a8696468b13916c6a011aee23
    {
      yield (WeightRef(bf16[512,2048], 'layers.14.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0130 // fingerprint=6cc43b98116e37d3f8eb8340d2daa6479d6b1f4992ae38c4d0ebd72eed4f20f0
    {
      yield (WeightRef(bf16[512,2048], 'layers.14.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0131 // fingerprint=c9c922b7cd5c185206a3162563648453a18eb2b0aea31b59d03e8874df6bb769
    {
      yield (WeightRef(bf16[2048,2048], 'layers.14.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0132 // fingerprint=cb9279e28f1c0621aeb335e354b783560f2e1ef82d4681ea509a20b30da0acaf
    {
      yield (WeightRef(bf16[2048], 'layers.14.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.14.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0133 // fingerprint=499be20695cafabae0eadadfef8ce1393a05ab5d92882e53ed4179e34e32645c
    {
      yield (WeightRef(bf16[8192,2048], 'layers.14.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0134 // fingerprint=5cc4b830f4345478120e09b2323289022721a44100178ccb6687ad7751b6aa45
    {
      yield (WeightRef(bf16[8192,2048], 'layers.14.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0135 // fingerprint=1af2826762c810a183347c9fd12951d6baee5831364a8d7d70d90db2f1c2472c
    {
      yield (WeightRef(bf16[2048,8192], 'layers.14.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.14.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0136 // fingerprint=904a96a58d0339684362e93abd84414a531c7d3686fde5f73cbb42d16462f35b
    {
      yield (WeightRef(bf16[2048], 'layers.15.input_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.15.input_layernorm.weight'))
    }
    constant_recipe constant_recipe_0137 // fingerprint=c0a6fdac16cbc7e63adb1b660e3652c415c8a8a68bec811e4a782a3b3df22366
    {
      yield (WeightRef(bf16[2048,2048], 'layers.15.self_attn.q_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.self_attn.q_proj.weight'))
    }
    constant_recipe constant_recipe_0138 // fingerprint=70c0e513262c6f85aa877a769289f35d12bc71d106509a32889c1e9b76269590
    {
      yield (WeightRef(bf16[512,2048], 'layers.15.self_attn.k_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.self_attn.k_proj.weight'))
    }
    constant_recipe constant_recipe_0139 // fingerprint=43fc9259423be9e493a3be19c5f256780b69b35b93be6d16a42a2ec07b5e87eb
    {
      yield (WeightRef(bf16[512,2048], 'layers.15.self_attn.v_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.self_attn.v_proj.weight'))
    }
    constant_recipe constant_recipe_0140 // fingerprint=7c19c9515c4782f247399436d86de53ba7be1e8def5a27e1299cb17328c69edf
    {
      yield (WeightRef(bf16[2048,2048], 'layers.15.self_attn.o_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.self_attn.o_proj.weight'))
    }
    constant_recipe constant_recipe_0141 // fingerprint=852301acd115c736cabafa5cb00a268827c6a951d737257e0bc8641170828a8e
    {
      yield (WeightRef(bf16[2048], 'layers.15.post_attention_layernorm.weight', Source: 'model.safetensors', Key: 'model.layers.15.post_attention_layernorm.weight'))
    }
    constant_recipe constant_recipe_0142 // fingerprint=5325a28b41175a1c0a196f3b9f757af5012e3e168b6acd6f44f4631fa8d23ceb
    {
      yield (WeightRef(bf16[8192,2048], 'layers.15.mlp.gate_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.mlp.gate_proj.weight'))
    }
    constant_recipe constant_recipe_0143 // fingerprint=84460eca4230b393edcbbb090b1b2e709366658db020355515f91869bfd7f3a0
    {
      yield (WeightRef(bf16[8192,2048], 'layers.15.mlp.up_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.mlp.up_proj.weight'))
    }
    constant_recipe constant_recipe_0144 // fingerprint=31da5077e51fa6f5987b013c1e7f5b8c6e6591a29a27b3d9433f77df5019912b
    {
      yield (WeightRef(bf16[2048,8192], 'layers.15.mlp.down_proj.weight', Source: 'model.safetensors', Key: 'model.layers.15.mlp.down_proj.weight'))
    }
    constant_recipe constant_recipe_0145 // fingerprint=34d480cf2bb6b7df7fc9988b4d805a13cfd327f228c82636d8d43d8273218692
    {
      yield (WeightRef(bf16[2048], 'norm.weight', Source: 'model.safetensors', Key: 'model.norm.weight'))
    }
    %w0   = Distributed.ShardedView(NewType: bf16[128256,2048], (B,B), [a:1], Partial: , ConstAssetRef(bf16[128256,2048], Recipe: 'constant_recipe_0000', Output: 'w_embed_tokens_weight')): // {bf16[128256,2048], (B,B), [128256,2048], } name='w_embed_tokens_weight.reshard2'
    %w1   = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0001', Output: 'w_layer_0_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_0_input_layernorm_weight.reshard11'
    %w2   = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0002', Output: 'w_layer_0_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_0_self_attn_q_proj_weight.reshard12'
    %w3   = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0003', Output: 'w_layer_0_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_0_self_attn_k_proj_weight.reshard13'
    %w4   = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0004', Output: 'w_layer_0_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_0_self_attn_v_proj_weight.reshard14'
    %w5   = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0005', Output: 'w_layer_0_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_0_self_attn_o_proj_weight.reshard15'
    %w6   = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0006', Output: 'w_layer_0_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_0_post_attention_layernorm_weight.reshard16'
    %w7   = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0007', Output: 'w_layer_0_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_0_mlp_gate_proj_weight.reshard17'
    %w8   = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0008', Output: 'w_layer_0_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_0_mlp_up_proj_weight.reshard18'
    %w9   = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0009', Output: 'w_layer_0_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_0_mlp_down_proj_weight.reshard19'
    %w10  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0010', Output: 'w_layer_1_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_1_input_layernorm_weight.reshard22'
    %w11  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0011', Output: 'w_layer_1_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_1_self_attn_q_proj_weight.reshard23'
    %w12  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0012', Output: 'w_layer_1_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_1_self_attn_k_proj_weight.reshard24'
    %w13  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0013', Output: 'w_layer_1_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_1_self_attn_v_proj_weight.reshard25'
    %w14  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0014', Output: 'w_layer_1_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_1_self_attn_o_proj_weight.reshard26'
    %w15  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0015', Output: 'w_layer_1_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_1_post_attention_layernorm_weight.reshard27'
    %w16  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0016', Output: 'w_layer_1_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_1_mlp_gate_proj_weight.reshard28'
    %w17  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0017', Output: 'w_layer_1_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_1_mlp_up_proj_weight.reshard29'
    %w18  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0018', Output: 'w_layer_1_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_1_mlp_down_proj_weight.reshard30'
    %w19  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0019', Output: 'w_layer_2_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_2_input_layernorm_weight.reshard31'
    %w20  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0020', Output: 'w_layer_2_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_2_self_attn_q_proj_weight.reshard32'
    %w21  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0021', Output: 'w_layer_2_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_2_self_attn_k_proj_weight.reshard33'
    %w22  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0022', Output: 'w_layer_2_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_2_self_attn_v_proj_weight.reshard34'
    %w23  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0023', Output: 'w_layer_2_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_2_self_attn_o_proj_weight.reshard35'
    %w24  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0024', Output: 'w_layer_2_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_2_post_attention_layernorm_weight.reshard36'
    %w25  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0025', Output: 'w_layer_2_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_2_mlp_gate_proj_weight.reshard37'
    %w26  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0026', Output: 'w_layer_2_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_2_mlp_up_proj_weight.reshard38'
    %w27  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0027', Output: 'w_layer_2_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_2_mlp_down_proj_weight.reshard39'
    %w28  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0028', Output: 'w_layer_3_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_3_input_layernorm_weight.reshard40'
    %w29  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0029', Output: 'w_layer_3_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_3_self_attn_q_proj_weight.reshard41'
    %w30  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0030', Output: 'w_layer_3_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_3_self_attn_k_proj_weight.reshard42'
    %w31  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0031', Output: 'w_layer_3_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_3_self_attn_v_proj_weight.reshard43'
    %w32  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0032', Output: 'w_layer_3_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_3_self_attn_o_proj_weight.reshard44'
    %w33  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0033', Output: 'w_layer_3_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_3_post_attention_layernorm_weight.reshard45'
    %w34  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0034', Output: 'w_layer_3_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_3_mlp_gate_proj_weight.reshard46'
    %w35  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0035', Output: 'w_layer_3_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_3_mlp_up_proj_weight.reshard47'
    %w36  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0036', Output: 'w_layer_3_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_3_mlp_down_proj_weight.reshard48'
    %w37  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0037', Output: 'w_layer_4_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_4_input_layernorm_weight.reshard49'
    %w38  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0038', Output: 'w_layer_4_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_4_self_attn_q_proj_weight.reshard50'
    %w39  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0039', Output: 'w_layer_4_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_4_self_attn_k_proj_weight.reshard51'
    %w40  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0040', Output: 'w_layer_4_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_4_self_attn_v_proj_weight.reshard52'
    %w41  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0041', Output: 'w_layer_4_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_4_self_attn_o_proj_weight.reshard53'
    %w42  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0042', Output: 'w_layer_4_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_4_post_attention_layernorm_weight.reshard54'
    %w43  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0043', Output: 'w_layer_4_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_4_mlp_gate_proj_weight.reshard55'
    %w44  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0044', Output: 'w_layer_4_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_4_mlp_up_proj_weight.reshard56'
    %w45  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0045', Output: 'w_layer_4_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_4_mlp_down_proj_weight.reshard57'
    %w46  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0046', Output: 'w_layer_5_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_5_input_layernorm_weight.reshard58'
    %w47  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0047', Output: 'w_layer_5_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_5_self_attn_q_proj_weight.reshard59'
    %w48  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0048', Output: 'w_layer_5_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_5_self_attn_k_proj_weight.reshard60'
    %w49  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0049', Output: 'w_layer_5_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_5_self_attn_v_proj_weight.reshard61'
    %w50  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0050', Output: 'w_layer_5_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_5_self_attn_o_proj_weight.reshard62'
    %w51  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0051', Output: 'w_layer_5_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_5_post_attention_layernorm_weight.reshard63'
    %w52  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0052', Output: 'w_layer_5_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_5_mlp_gate_proj_weight.reshard64'
    %w53  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0053', Output: 'w_layer_5_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_5_mlp_up_proj_weight.reshard65'
    %w54  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0054', Output: 'w_layer_5_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_5_mlp_down_proj_weight.reshard66'
    %w55  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0055', Output: 'w_layer_6_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_6_input_layernorm_weight.reshard67'
    %w56  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0056', Output: 'w_layer_6_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_6_self_attn_q_proj_weight.reshard68'
    %w57  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0057', Output: 'w_layer_6_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_6_self_attn_k_proj_weight.reshard69'
    %w58  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0058', Output: 'w_layer_6_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_6_self_attn_v_proj_weight.reshard70'
    %w59  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0059', Output: 'w_layer_6_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_6_self_attn_o_proj_weight.reshard71'
    %w60  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0060', Output: 'w_layer_6_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_6_post_attention_layernorm_weight.reshard72'
    %w61  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0061', Output: 'w_layer_6_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_6_mlp_gate_proj_weight.reshard73'
    %w62  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0062', Output: 'w_layer_6_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_6_mlp_up_proj_weight.reshard74'
    %w63  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0063', Output: 'w_layer_6_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_6_mlp_down_proj_weight.reshard75'
    %w64  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0064', Output: 'w_layer_7_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_7_input_layernorm_weight.reshard76'
    %w65  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0065', Output: 'w_layer_7_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_7_self_attn_q_proj_weight.reshard77'
    %w66  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0066', Output: 'w_layer_7_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_7_self_attn_k_proj_weight.reshard78'
    %w67  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0067', Output: 'w_layer_7_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_7_self_attn_v_proj_weight.reshard79'
    %w68  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0068', Output: 'w_layer_7_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_7_self_attn_o_proj_weight.reshard80'
    %w69  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0069', Output: 'w_layer_7_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_7_post_attention_layernorm_weight.reshard81'
    %w70  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0070', Output: 'w_layer_7_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_7_mlp_gate_proj_weight.reshard82'
    %w71  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0071', Output: 'w_layer_7_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_7_mlp_up_proj_weight.reshard83'
    %w72  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0072', Output: 'w_layer_7_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_7_mlp_down_proj_weight.reshard84'
    %w73  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0073', Output: 'w_layer_8_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_8_input_layernorm_weight.reshard85'
    %w74  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0074', Output: 'w_layer_8_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_8_self_attn_q_proj_weight.reshard86'
    %w75  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0075', Output: 'w_layer_8_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_8_self_attn_k_proj_weight.reshard87'
    %w76  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0076', Output: 'w_layer_8_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_8_self_attn_v_proj_weight.reshard88'
    %w77  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0077', Output: 'w_layer_8_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_8_self_attn_o_proj_weight.reshard89'
    %w78  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0078', Output: 'w_layer_8_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_8_post_attention_layernorm_weight.reshard90'
    %w79  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0079', Output: 'w_layer_8_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_8_mlp_gate_proj_weight.reshard91'
    %w80  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0080', Output: 'w_layer_8_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_8_mlp_up_proj_weight.reshard92'
    %w81  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0081', Output: 'w_layer_8_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_8_mlp_down_proj_weight.reshard93'
    %w82  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0082', Output: 'w_layer_9_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_9_input_layernorm_weight.reshard94'
    %w83  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0083', Output: 'w_layer_9_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_9_self_attn_q_proj_weight.reshard95'
    %w84  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0084', Output: 'w_layer_9_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_9_self_attn_k_proj_weight.reshard96'
    %w85  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0085', Output: 'w_layer_9_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_9_self_attn_v_proj_weight.reshard97'
    %w86  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0086', Output: 'w_layer_9_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_9_self_attn_o_proj_weight.reshard98'
    %w87  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0087', Output: 'w_layer_9_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_9_post_attention_layernorm_weight.reshard99'
    %w88  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0088', Output: 'w_layer_9_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_9_mlp_gate_proj_weight.reshard100'
    %w89  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0089', Output: 'w_layer_9_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_9_mlp_up_proj_weight.reshard101'
    %w90  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0090', Output: 'w_layer_9_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_9_mlp_down_proj_weight.reshard102'
    %w91  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0091', Output: 'w_layer_10_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_10_input_layernorm_weight.reshard103'
    %w92  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0092', Output: 'w_layer_10_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_10_self_attn_q_proj_weight.reshard104'
    %w93  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0093', Output: 'w_layer_10_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_10_self_attn_k_proj_weight.reshard105'
    %w94  = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0094', Output: 'w_layer_10_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_10_self_attn_v_proj_weight.reshard106'
    %w95  = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0095', Output: 'w_layer_10_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_10_self_attn_o_proj_weight.reshard107'
    %w96  = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0096', Output: 'w_layer_10_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_10_post_attention_layernorm_weight.reshard108'
    %w97  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0097', Output: 'w_layer_10_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_10_mlp_gate_proj_weight.reshard109'
    %w98  = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0098', Output: 'w_layer_10_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_10_mlp_up_proj_weight.reshard110'
    %w99  = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0099', Output: 'w_layer_10_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_10_mlp_down_proj_weight.reshard111'
    %w100 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0100', Output: 'w_layer_11_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_11_input_layernorm_weight.reshard112'
    %w101 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0101', Output: 'w_layer_11_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_11_self_attn_q_proj_weight.reshard113'
    %w102 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0102', Output: 'w_layer_11_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_11_self_attn_k_proj_weight.reshard114'
    %w103 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0103', Output: 'w_layer_11_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_11_self_attn_v_proj_weight.reshard115'
    %w104 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0104', Output: 'w_layer_11_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_11_self_attn_o_proj_weight.reshard116'
    %w105 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0105', Output: 'w_layer_11_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_11_post_attention_layernorm_weight.reshard117'
    %w106 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0106', Output: 'w_layer_11_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_11_mlp_gate_proj_weight.reshard118'
    %w107 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0107', Output: 'w_layer_11_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_11_mlp_up_proj_weight.reshard119'
    %w108 = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0108', Output: 'w_layer_11_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_11_mlp_down_proj_weight.reshard120'
    %w109 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0109', Output: 'w_layer_12_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_12_input_layernorm_weight.reshard121'
    %w110 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0110', Output: 'w_layer_12_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_12_self_attn_q_proj_weight.reshard122'
    %w111 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0111', Output: 'w_layer_12_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_12_self_attn_k_proj_weight.reshard123'
    %w112 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0112', Output: 'w_layer_12_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_12_self_attn_v_proj_weight.reshard124'
    %w113 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0113', Output: 'w_layer_12_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_12_self_attn_o_proj_weight.reshard125'
    %w114 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0114', Output: 'w_layer_12_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_12_post_attention_layernorm_weight.reshard126'
    %w115 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0115', Output: 'w_layer_12_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_12_mlp_gate_proj_weight.reshard127'
    %w116 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0116', Output: 'w_layer_12_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_12_mlp_up_proj_weight.reshard128'
    %w117 = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0117', Output: 'w_layer_12_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_12_mlp_down_proj_weight.reshard129'
    %w118 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0118', Output: 'w_layer_13_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_13_input_layernorm_weight.reshard130'
    %w119 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0119', Output: 'w_layer_13_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_13_self_attn_q_proj_weight.reshard131'
    %w120 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0120', Output: 'w_layer_13_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_13_self_attn_k_proj_weight.reshard132'
    %w121 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0121', Output: 'w_layer_13_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_13_self_attn_v_proj_weight.reshard133'
    %w122 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0122', Output: 'w_layer_13_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_13_self_attn_o_proj_weight.reshard134'
    %w123 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0123', Output: 'w_layer_13_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_13_post_attention_layernorm_weight.reshard135'
    %w124 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0124', Output: 'w_layer_13_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_13_mlp_gate_proj_weight.reshard136'
    %w125 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0125', Output: 'w_layer_13_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_13_mlp_up_proj_weight.reshard137'
    %w126 = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0126', Output: 'w_layer_13_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_13_mlp_down_proj_weight.reshard138'
    %w127 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0127', Output: 'w_layer_14_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_14_input_layernorm_weight.reshard139'
    %w128 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0128', Output: 'w_layer_14_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_14_self_attn_q_proj_weight.reshard140'
    %w129 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0129', Output: 'w_layer_14_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_14_self_attn_k_proj_weight.reshard141'
    %w130 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0130', Output: 'w_layer_14_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_14_self_attn_v_proj_weight.reshard142'
    %w131 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0131', Output: 'w_layer_14_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_14_self_attn_o_proj_weight.reshard143'
    %w132 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0132', Output: 'w_layer_14_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_14_post_attention_layernorm_weight.reshard144'
    %w133 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0133', Output: 'w_layer_14_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_14_mlp_gate_proj_weight.reshard145'
    %w134 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0134', Output: 'w_layer_14_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_14_mlp_up_proj_weight.reshard146'
    %w135 = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0135', Output: 'w_layer_14_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_14_mlp_down_proj_weight.reshard147'
    %w136 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0136', Output: 'w_layer_15_input_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_15_input_layernorm_weight.reshard148'
    %w137 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0137', Output: 'w_layer_15_self_attn_q_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_15_self_attn_q_proj_weight.reshard149'
    %w138 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0138', Output: 'w_layer_15_self_attn_k_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_15_self_attn_k_proj_weight.reshard150'
    %w139 = Distributed.ShardedView(NewType: bf16[512,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[512,2048], Recipe: 'constant_recipe_0139', Output: 'w_layer_15_self_attn_v_proj_weight')): // {bf16[512,2048], (B,B), [512,2048], } name='w_layer_15_self_attn_v_proj_weight.reshard151'
    %w140 = Distributed.ShardedView(NewType: bf16[2048,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,2048], Recipe: 'constant_recipe_0140', Output: 'w_layer_15_self_attn_o_proj_weight')): // {bf16[2048,2048], (B,B), [2048,2048], } name='w_layer_15_self_attn_o_proj_weight.reshard152'
    %w141 = Distributed.ShardedView(NewType: bf16[2048], (B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0141', Output: 'w_layer_15_post_attention_layernorm_weight')): // {bf16[2048], (B), [2048], } name='w_layer_15_post_attention_layernorm_weight.reshard153'
    %w142 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0142', Output: 'w_layer_15_mlp_gate_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_15_mlp_gate_proj_weight.reshard154'
    %w143 = Distributed.ShardedView(NewType: bf16[8192,2048], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[8192,2048], Recipe: 'constant_recipe_0143', Output: 'w_layer_15_mlp_up_proj_weight')): // {bf16[8192,2048], (B,B), [8192,2048], } name='w_layer_15_mlp_up_proj_weight.reshard155'
    %w144 = Distributed.ShardedView(NewType: bf16[2048,8192], (B,B), [y:8,x:16], Partial: , ConstAssetRef(bf16[2048,8192], Recipe: 'constant_recipe_0144', Output: 'w_layer_15_mlp_down_proj_weight')): // {bf16[2048,8192], (B,B), [2048,8192], } name='w_layer_15_mlp_down_proj_weight.reshard156'
    %w145 = Distributed.ShardedView(NewType: bf16[2048], (B), [a:1], Partial: , ConstAssetRef(bf16[2048], Recipe: 'constant_recipe_0145', Output: 'w_norm_weight')): // {bf16[2048], (B), [2048], } name='w_norm_weight.reshard158'
  }
  // compute
  %0  = Distributed.ShardedView(NewType: i32[1], (B), [a:1], Partial: , %input_ids): // {i32[1], (B), [1], } name='input_ids.reshard1'
  %1  = NN.Embedding(PaddingIdx: None, %0, %w0): // {bf16[1,2048], (B,B), [1,2048], } name='token_embedding'
  %2  = NN.RotaryEmbedding(AttentionScaling: 1.0, HeadDim: 64, InverseFrequencies: [1.0, 0.663601279258728, 0.44036662578582764, 0.2922278344631195, 0.193922758102417, 0.12868738174438477, 0.08539710193872452, 0.05666961893439293, 0.03760603070259094, 0.02495540864765644, 0.016560440883040428, 0.010989529080688953, 0.00729266507551074, 0.00483942124992609, 0.0032114461064338684, 0.0012905480107292533, 0.000429556705057621, 9.708286233944818e-05, 1.9461638657958247e-05, 1.291476746700937e-05, 8.570255886297673e-06, 5.687232260243036e-06, 3.7740544485131977e-06, 2.504467147446121e-06, 1.6619674170215148e-06, 1.1028836297555245e-06, 7.318749339901842e-07, 4.856731266045244e-07, 3.2229328894572973e-07, 2.1387423032592778e-07, 1.4192720243499934e-07, 9.418306490260875e-08], Theta: 500000.0, %1, %paged_attention_kv_cache): // ({f32[1,1,64], (B,B,B), [1,1,64], }, {f32[1,1,64], (B,B,B), [1,1,64], }) !read<paged_attention_kv_cache> name='main_rotary_embedding'
  %3  = GetItem(%2, 0): // {f32[1,1,64], (B,B,B), [1,1,64], } name='main_rotary_cos'
  %4  = GetItem(%2, 1): // {f32[1,1,64], (B,B,B), [1,1,64], } name='main_rotary_sin'
  %5  = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [y:8,x:16], Partial: , %1): // {bf16[1,2048], (B,B), [1,2048], } name='token_embedding.reshard10'
  %6  = Distributed.ShardedView(NewType: f32[1,1,64], (B,B,B), [y:8,x:16], Partial: , %3): // {f32[1,1,64], (B,B,B), [1,1,64], } name='main_rotary_cos.reshard20'
  %7  = Distributed.ShardedView(NewType: f32[1,1,64], (B,B,B), [y:8,x:16], Partial: , %4): // {f32[1,1,64], (B,B,B), [1,1,64], } name='main_rotary_sin.reshard21'
  %8  = Call(Callee: 'decode_layer', %5, %paged_attention_kv_cache, %w1, %w2, %w3, %w4, %w5, %w6, %w7, %w8, %w9, const(i32[] : 0), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_0_decode_layer_call'
  %9  = GetItem(%8, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_0_decoder_output'
  %10 = GetItem(%8, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_0_updated_state'
  %11 = Call(Callee: 'decode_layer', %9, %10, %w10, %w11, %w12, %w13, %w14, %w15, %w16, %w17, %w18, const(i32[] : 1), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_1_decode_layer_call'
  %12 = GetItem(%11, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_1_decoder_output'
  %13 = GetItem(%11, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_1_updated_state'
  %14 = Call(Callee: 'decode_layer', %12, %13, %w19, %w20, %w21, %w22, %w23, %w24, %w25, %w26, %w27, const(i32[] : 2), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_2_decode_layer_call'
  %15 = GetItem(%14, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_2_decoder_output'
  %16 = GetItem(%14, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_2_updated_state'
  %17 = Call(Callee: 'decode_layer', %15, %16, %w28, %w29, %w30, %w31, %w32, %w33, %w34, %w35, %w36, const(i32[] : 3), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_3_decode_layer_call'
  %18 = GetItem(%17, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_3_decoder_output'
  %19 = GetItem(%17, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_3_updated_state'
  %20 = Call(Callee: 'decode_layer', %18, %19, %w37, %w38, %w39, %w40, %w41, %w42, %w43, %w44, %w45, const(i32[] : 4), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_4_decode_layer_call'
  %21 = GetItem(%20, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_4_decoder_output'
  %22 = GetItem(%20, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_4_updated_state'
  %23 = Call(Callee: 'decode_layer', %21, %22, %w46, %w47, %w48, %w49, %w50, %w51, %w52, %w53, %w54, const(i32[] : 5), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_5_decode_layer_call'
  %24 = GetItem(%23, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_5_decoder_output'
  %25 = GetItem(%23, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_5_updated_state'
  %26 = Call(Callee: 'decode_layer', %24, %25, %w55, %w56, %w57, %w58, %w59, %w60, %w61, %w62, %w63, const(i32[] : 6), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_6_decode_layer_call'
  %27 = GetItem(%26, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_6_decoder_output'
  %28 = GetItem(%26, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_6_updated_state'
  %29 = Call(Callee: 'decode_layer', %27, %28, %w64, %w65, %w66, %w67, %w68, %w69, %w70, %w71, %w72, const(i32[] : 7), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_7_decode_layer_call'
  %30 = GetItem(%29, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_7_decoder_output'
  %31 = GetItem(%29, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_7_updated_state'
  %32 = Call(Callee: 'decode_layer', %30, %31, %w73, %w74, %w75, %w76, %w77, %w78, %w79, %w80, %w81, const(i32[] : 8), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_8_decode_layer_call'
  %33 = GetItem(%32, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_8_decoder_output'
  %34 = GetItem(%32, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_8_updated_state'
  %35 = Call(Callee: 'decode_layer', %33, %34, %w82, %w83, %w84, %w85, %w86, %w87, %w88, %w89, %w90, const(i32[] : 9), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_9_decode_layer_call'
  %36 = GetItem(%35, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_9_decoder_output'
  %37 = GetItem(%35, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_9_updated_state'
  %38 = Call(Callee: 'decode_layer', %36, %37, %w91, %w92, %w93, %w94, %w95, %w96, %w97, %w98, %w99, const(i32[] : 10), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_10_decode_layer_call'
  %39 = GetItem(%38, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_10_decoder_output'
  %40 = GetItem(%38, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_10_updated_state'
  %41 = Call(Callee: 'decode_layer', %39, %40, %w100, %w101, %w102, %w103, %w104, %w105, %w106, %w107, %w108, const(i32[] : 11), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_11_decode_layer_call'
  %42 = GetItem(%41, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_11_decoder_output'
  %43 = GetItem(%41, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_11_updated_state'
  %44 = Call(Callee: 'decode_layer', %42, %43, %w109, %w110, %w111, %w112, %w113, %w114, %w115, %w116, %w117, const(i32[] : 12), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_12_decode_layer_call'
  %45 = GetItem(%44, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_12_decoder_output'
  %46 = GetItem(%44, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_12_updated_state'
  %47 = Call(Callee: 'decode_layer', %45, %46, %w118, %w119, %w120, %w121, %w122, %w123, %w124, %w125, %w126, const(i32[] : 13), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_13_decode_layer_call'
  %48 = GetItem(%47, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_13_decoder_output'
  %49 = GetItem(%47, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_13_updated_state'
  %50 = Call(Callee: 'decode_layer', %48, %49, %w127, %w128, %w129, %w130, %w131, %w132, %w133, %w134, %w135, const(i32[] : 14), const(bool[] : False), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_14_decode_layer_call'
  %51 = GetItem(%50, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_14_decoder_output'
  %52 = GetItem(%50, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='layer_14_updated_state'
  %53 = Call(Callee: 'decode_layer', %51, %52, %w136, %w137, %w138, %w139, %w140, %w141, %w142, %w143, %w144, const(i32[] : 15), const(bool[] : True), %6, %7): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='layer_15_decode_layer_call'
  %54 = GetItem(%53, 0): // {bf16[1,2048], (B,B), [1,2048], } name='layer_15_decoder_output'
  %55 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [a:1], Partial: , %54): // {bf16[1,2048], (B,B), [1,2048], } name='layer_15_decoder_output.reshard157'
  %56 = NN.RmsLmHeadArgmax(Epsilon: 1e-05, WeightBias: 0.0, %55, %w145, %w0): // ({f32[1,128256], (B,B), [1,128256], }, {i32[1], (B), [1], }) name='logits_argmax'
  %57 = GetItem(%56, 0): // {f32[1,128256], (B,B), [1,128256], } name='logits'
  %58 = GetItem(%56, 1): // {i32[1], (B), [1], } name='next_token'
  %59 = GetItem(%53, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='updated_state'
  %60 = Distributed.ShardedView(NewType: f32[1,128256], (B,B), [y:8,x:16], Partial: , %57): // {f32[1,128256], (B,B), [1,128256], } name='logits.reshard164'
  %61 = Distributed.ShardedView(NewType: i32[1], (B), [y:8,x:16], Partial: , %58): // {i32[1], (B), [1], } name='next_token.reshard165'
  return (%60, %61, %59)
}
%decode_layer = fn(%decode_layer_hidden: {bf16[1,2048], (B,B), [1,2048], }, %decode_layer_state: &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, %decode_layer_input_norm_weight: {bf16[2048], (B), [2048], }, %decode_layer_q_weight: {bf16[2048,2048], (B,B), [2048,2048], }, %decode_layer_k_weight: {bf16[512,2048], (B,B), [512,2048], }, %decode_layer_v_weight: {bf16[512,2048], (B,B), [512,2048], }, %decode_layer_o_weight: {bf16[2048,2048], (B,B), [2048,2048], }, %decode_layer_post_norm_weight: {bf16[2048], (B), [2048], }, %decode_layer_gate_weight: {bf16[8192,2048], (B,B), [8192,2048], }, %decode_layer_up_weight: {bf16[8192,2048], (B,B), [8192,2048], }, %decode_layer_down_weight: {bf16[2048,8192], (B,B), [2048,8192], }, %decode_layer_layer_id: i32[], %decode_layer_advance_sequence: bool[], %decode_layer_rotary_cos: {f32[1,1,64], (B,B,B), [1,1,64], }, %decode_layer_rotary_sin: {f32[1,1,64], (B,B,B), [1,1,64], }): // ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}, {bf16[2048], (B), [2048], }, {bf16[2048,2048], (B,B), [2048,2048], }, {bf16[512,2048], (B,B), [512,2048], }, {bf16[512,2048], (B,B), [512,2048], }, {bf16[2048,2048], (B,B), [2048,2048], }, {bf16[2048], (B), [2048], }, {bf16[8192,2048], (B,B), [8192,2048], }, {bf16[8192,2048], (B,B), [8192,2048], }, {bf16[2048,8192], (B,B), [2048,8192], }, i32[], bool[], {f32[1,1,64], (B,B,B), [1,1,64], }, {f32[1,1,64], (B,B,B), [1,1,64], }) -> ({bf16[1,2048], (B,B), [1,2048], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]})
{
  weights {
    // display grouping only; not an execution schedule
    %w0 = Distributed.Boxing(NewType: bf16[2048], (B), [a:1], Partial: , %decode_layer_input_norm_weight): // {bf16[2048], (B), [2048], } name='decode_layer_input_norm_weight.reshard4'
    %w1 = Distributed.Boxing(NewType: bf16[2048,2048], (B,B), [a:1], Partial: , %decode_layer_q_weight): // {bf16[2048,2048], (B,B), [2048,2048], } name='decode_layer_q_weight.reshard5'
    %w2 = Distributed.Boxing(NewType: bf16[512,2048], (B,B), [a:1], Partial: , %decode_layer_k_weight): // {bf16[512,2048], (B,B), [512,2048], } name='decode_layer_k_weight.reshard6'
    %w3 = Distributed.Boxing(NewType: bf16[512,2048], (B,B), [a:1], Partial: , %decode_layer_v_weight): // {bf16[512,2048], (B,B), [512,2048], } name='decode_layer_v_weight.reshard7'
    %w4 = None(): // none name='decode_layer_qkv_projection.none'
    %w5 = Distributed.Boxing(NewType: bf16[2048,2048], (B,B), [a:1], Partial: , %decode_layer_o_weight): // {bf16[2048,2048], (B,B), [2048,2048], } name='decode_layer_o_weight.reshard159'
    %w6 = Distributed.Boxing(NewType: bf16[2048], (B), [a:1], Partial: , %decode_layer_post_norm_weight): // {bf16[2048], (B), [2048], } name='decode_layer_post_norm_weight.reshard160'
    %w7 = Distributed.Boxing(NewType: bf16[8192,2048], (B,B), [a:1], Partial: , %decode_layer_gate_weight): // {bf16[8192,2048], (B,B), [8192,2048], } name='decode_layer_gate_weight.reshard161'
    %w8 = Distributed.Boxing(NewType: bf16[8192,2048], (B,B), [a:1], Partial: , %decode_layer_up_weight): // {bf16[8192,2048], (B,B), [8192,2048], } name='decode_layer_up_weight.reshard162'
    %w9 = Distributed.Boxing(NewType: bf16[2048,8192], (B,B), [a:1], Partial: , %decode_layer_down_weight): // {bf16[2048,8192], (B,B), [2048,8192], } name='decode_layer_down_weight.reshard163'
  }
  // compute
  %0  = Distributed.Boxing(NewType: bf16[1,2048], (B,B), [a:1], Partial: , %decode_layer_hidden): // {bf16[1,2048], (B,B), [1,2048], } name='decode_layer_hidden.reshard3'
  %1  = Distributed.Boxing(NewType: f32[1,1,64], (B,B,B), [a:1], Partial: , %decode_layer_rotary_cos): // {f32[1,1,64], (B,B,B), [1,1,64], } name='decode_layer_rotary_cos.reshard8'
  %2  = Distributed.Boxing(NewType: f32[1,1,64], (B,B,B), [a:1], Partial: , %decode_layer_rotary_sin): // {f32[1,1,64], (B,B,B), [1,1,64], } name='decode_layer_rotary_sin.reshard9'
  %3  = NN.RmsQkvProj(Epsilon: 1e-05, RoundBeforeScale: True, %0, %w0, %w1, %w2, %w3, %1, %2, %decode_layer_state, %decode_layer_layer_id): // ({bf16[1,32,64], (B,B,B), [1,32,64], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='decode_layer_qkv_projection'
  %4  = GetItem(%3, 0): // {bf16[1,32,64], (B,B,B), [1,32,64], } name='decode_layer_qkv_projection.query'
  %5  = GetItem(%3, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='decode_layer_qkv_projection.state'
  %6  = NN.RopeKvCacheGqaDecode(Scale: 0.125, %4, %w4, %w4, %w4, %w4, %5, %decode_layer_layer_id, %decode_layer_advance_sequence): // ({bf16[1,32,64], (B,B,B), [1,32,64], }, &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]}) !read_write<paged_attention_kv_cache> name='decode_layer_paged_attention_unpacked.gqa'
  %7  = GetItem(%6, 0): // {bf16[1,32,64], (B,B,B), [1,32,64], } name='decode_layer_paged_attention_unpacked'
  %8  = Tensors.Reshape(Shape: [1, 2048], %7): // {bf16[1,2048], (B,B), [1,2048], } name='decode_layer_attention_merged'
  %9  = NN.MatMulResidual(PrefetchResidual: True, %8, %w5, %0): // {bf16[1,2048], (B,B), [1,2048], } name='decode_layer_after_attention'
  %10 = NN.RmsDenseMatMulGlu(Epsilon: 1e-05, GateClampMax: None, RoundActivation: True, UpClamp: None, WeightBias: 0.0, %9, %w6, %w7, %w8): // {bf16[1,8192], (B,B), [1,8192], } name='decode_layer_mlp_gate_up'
  %11 = NN.MatMulResidual(PrefetchResidual: True, %10, %w9, %9): // {bf16[1,2048], (B,B), [1,2048], } name='decode_layer_output'
  %12 = GetItem(%6, 1): // &paged_attention_kv_cache{kv_caches: bf16<8>[16,16,2,256,8,8], query_start_loc: i32[2], seq_lens: i32[1], slot_mapping: i64[1], block_table: i32[1,16]} name='decode_layer_updated_state'
  %13 = Distributed.ShardedView(NewType: bf16[1,2048], (B,B), [y:8,x:16], Partial: , %11): // {bf16[1,2048], (B,B), [1,2048], } name='decode_layer_output.reshard166'
  return (%13, %12)
}
