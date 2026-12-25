# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega.evaluator import TorchEvaluator, create_paged_attention_state
from flagmega.evaluator import CheckpointWeightResolver
from flagmega.importer import MemoryCheckpoint, Qwen3ModelImporter, TensorInfo, import_model
from flagmega.diagnostics import DumpFlags, DumpManager
from flagmega.ir import DType, emit_module, load_module

from tests.integration.qwen3.helpers import full_checkpoint


def test_full_model_importer_builds_every_layer_lm_head_and_sampling():
    source = full_checkpoint(num_hidden_layers=2)
    importer = Qwen3ModelImporter(source, block_size=4, num_blocks=2)
    module = importer.import_module()
    function = module.function_map["main"]

    assert module.metadata["num_layers"] == 2
    assert module.metadata["output_boundary"] == "logits_fp32_and_greedy_token"
    assert function.parameters == ("input_ids", "positions", "logits_indices", "paged_attention_kv_cache")
    assert function.outputs == ("logits", "next_token", "updated_state")
    decode_layer = module.function_map["decode_layer"]
    assert decode_layer.attrs == {
        "calling_convention": "device",
        "noinline": True,
        "reusable": True,
    }
    assert module.node_map["decode_layer_qkv_projection"].op == ("nn.qkv_parallel_linear")
    assert module.node_map["decode_layer_query_rope"].op == "nn.rope"
    assert module.node_map["decode_layer_key_cache_update"].op == ("nn.update_paged_attention_kv_cache")
    assert module.node_map["decode_layer_paged_attention"].op == ("nn.paged_attention")
    assert module.node_map["decode_layer_attention_output"].op == "math.matmul"
    calls = tuple(node for node in module.nodes if node.op == "builtin.call")
    assert tuple(node.attrs["callee"] for node in calls) == ("decode_layer", "decode_layer")
    assert module.node_map["layer_0_id"].attrs["value"] == 0
    assert module.node_map["layer_1_id"].attrs["value"] == 1
    assert not any("advance_sequence" in node.id for node in module.nodes)
    assert module.node_map["select_logits_hidden"].inputs[1] == "logits_indices"
    assert module.node_map["lm_head"].inputs[1] == "w_embed_tokens_weight"
    assert module.node_map["next_token"].op == "nn.greedy_sample"


def test_full_model_python_ir_round_trips_and_architecture_dispatches(tmp_path):
    module = import_model(full_checkpoint(num_hidden_layers=2))
    path = emit_module(module, tmp_path / "qwen3_full.py")
    source = path.read_text(encoding="utf-8")

    assert "F.nn.greedy_sample(" in source
    assert "F.builtin.call(" in source
    assert "name='layer_1_decode_layer_call'" in source
    assert "'noinline': True" in source
    assert load_module(path).semantic_hash == module.semantic_hash


def test_full_model_importer_fp16_is_explicit_and_matches_bf16_reference():
    source = full_checkpoint(num_hidden_layers=1)
    fp16 = MemoryCheckpoint(
        source.config,
        {
            key: TensorInfo(key, DType.FLOAT16, info.shape, info.source)
            for key in source.keys
            for info in (source.tensor_info(key),)
        },
        {key: source.load_tensor(key).to(torch.float16) for key in source.keys},
    )

    def run(checkpoint, dtype):
        importer = Qwen3ModelImporter(checkpoint, block_size=4, num_blocks=2, compute_dtype=dtype)
        module = importer.import_module()
        state = create_paged_attention_state(importer.state_config).bind_batch(
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([1], dtype=torch.int32),
            slot_mapping=torch.tensor([0], dtype=torch.int64),
            block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        )
        result = TorchEvaluator(CheckpointWeightResolver(checkpoint)).run(
            module,
            {
                "input_ids": torch.tensor([3], dtype=torch.int32),
                "positions": torch.tensor([0], dtype=torch.int32),
                "logits_indices": torch.tensor([0], dtype=torch.int32),
                "paged_attention_kv_cache": state,
            },
        )
        return module, result, importer.state_config

    bf16_module, (bf16_logits, bf16_token, _), _ = run(source, DType.BFLOAT16)
    fp16_module, (fp16_logits, fp16_token, _), fp16_state_config = run(fp16, DType.FLOAT16)

    assert bf16_module.metadata["compute_dtype"] == DType.BFLOAT16.value
    assert fp16_module.metadata["compute_dtype"] == DType.FLOAT16.value
    assert fp16_state_config.cache_dtype == DType.FLOAT16
    assert fp16_logits.dtype == torch.float32
    torch.testing.assert_close(fp16_logits, bf16_logits, rtol=5e-2, atol=5e-3)
    torch.testing.assert_close(fp16_token, bf16_token)


def test_full_model_evaluator_updates_all_layer_cache_and_samples_argmax():
    source = full_checkpoint(num_hidden_layers=2)
    importer = Qwen3ModelImporter(source, block_size=4, num_blocks=2)
    module = importer.import_module()
    state = create_paged_attention_state(importer.state_config)
    state = state.bind_batch(
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        slot_mapping=torch.tensor([0], dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
    )

    logits, next_token, updated_state = TorchEvaluator(CheckpointWeightResolver(source)).run(
        module,
        {
            "input_ids": torch.tensor([3], dtype=torch.int32),
            "positions": torch.tensor([0], dtype=torch.int32),
            "logits_indices": torch.tensor([0], dtype=torch.int32),
            "paged_attention_kv_cache": state,
        },
    )

    assert logits.shape == (1, 32)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(next_token, logits.argmax(dim=-1).to(torch.int32))
    assert updated_state is state
    assert state.seq_lens.tolist() == [1]
    assert all(torch.count_nonzero(state.kv_caches[0, layer]).item() > 0 for layer in range(2))


def test_full_model_function_dump_separates_main_and_decode_layer_and_merges(tmp_path):
    module = import_model(full_checkpoint(num_hidden_layers=2))
    dumper = DumpManager(tmp_path, DumpFlags.PASS_IR).root

    emitted = dumper.dump_module(module, "After", category=DumpFlags.PASS_IR)

    assert emitted is not None
    assert {value.function for value in emitted.functions} == {"main", "decode_layer"}
    main_source = (tmp_path / "After" / "main.py").read_text(encoding="utf-8")
    layer_source = (tmp_path / "After" / "decode_layer.py").read_text(encoding="utf-8")
    assert "F.builtin.call(" in main_source
    assert "F.nn.qwen3_paged_attention(" not in main_source
    assert "F.nn.qkv_parallel_linear(" in layer_source
    assert "F.nn.rotary_embedding(" in main_source
    assert "F.nn.rotary_embedding(" not in layer_source
    assert "F.nn.rope(" in layer_source
    assert "F.nn.update_paged_attention_kv_cache(" in layer_source
    assert "F.nn.paged_attention(" in layer_source
    assert "F.nn.qwen3_paged_attention(" not in layer_source
    assert "F.builtin.call(" not in layer_source
    assert load_module(tmp_path / "After") == module
