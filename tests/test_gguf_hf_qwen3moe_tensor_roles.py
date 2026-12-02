"""Qwen3-MoE tensor-role mapping is shape/source grounded, not payload equivalence."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from dataclasses import replace

import pytest

from mailcpu.computational_objects import ComputationalObjectStore
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.packed_gguf_weight_ground import PackedGGUFWeightSnapshot
from mailcpu.hf_model_ground import HFModelGround
from mailcpu.gguf_hf_qwen3moe_crosswalk import Qwen3MoEGGUFHFCrosswalk
from mailcpu.gguf_hf_qwen3moe_tensor_roles import (
    GGUFTensorRoleCrosswalkRefused,
    Qwen3MoEGGUFTensorRoleCrosswalk,
)


REPOSITORY = "Qwen/Qwen3-30B-A3B"
REVISION = "e187836637046dedaf8a1f27c91bf65c5175cc97"
HFR_SHARD = "model.safetensors"


class _MemoryPages:
    page_size = 4096

    def __init__(self):
        self.pages = {}

    def put_page(self, page):
        digest = hashlib.sha256(page).hexdigest()
        self.pages[digest] = page
        return digest

    def get_page(self, digest):
        return self.pages[digest]


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(value: bytes):
    return _u64(len(value)) + value


def _meta(key: str, value_type: int, value: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _tensor(name: str, shape: tuple[int, ...], type_id: int, offset: int):
    return (
        _string(name.encode("utf-8"))
        + _u32(len(shape))
        + b"".join(_u64(dimension) for dimension in shape)
        + _u32(type_id)
        + _u64(offset)
    )


def _token_array(count: int):
    return _u32(8) + _u64(count) + b"".join(_string(f"tok{i}".encode()) for i in range(count))


def _config(*, tied=False, dense_layer_step=1):
    return {
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "decoder_sparse_step": dense_layer_step,
        "eos_token_id": 2,
        "head_dim": 2,
        "hidden_act": "silu",
        "hidden_size": 8,
        "initializer_range": 0.02,
        "intermediate_size": 16,
        "max_position_embeddings": 64,
        "max_window_layers": 2,
        "mlp_only_layers": [],
        "model_type": "qwen3_moe",
        "moe_intermediate_size": 4,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "output_router_logits": False,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 10000.0,
        "router_aux_loss_coef": 0.001,
        "sliding_window": None,
        "tie_word_embeddings": tied,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.51.0",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 5,
    }


def _hf_shapes(config, *, tied=False, extra=False):
    h = config["hidden_size"]
    v = config["vocab_size"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    e = config["num_experts"]
    f = config["moe_intermediate_size"]
    tensors = [
        ("model.embed_tokens.weight", (v, h)),
        ("model.norm.weight", (h,)),
    ]
    if not tied:
        tensors.append(("lm_head.weight", (v, h)))

    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        tensors.extend([
            (f"{prefix}.input_layernorm.weight", (h,)),
            (f"{prefix}.self_attn.q_proj.weight", (q, h)),
            (f"{prefix}.self_attn.k_proj.weight", (kv, h)),
            (f"{prefix}.self_attn.v_proj.weight", (kv, h)),
            (f"{prefix}.self_attn.q_norm.weight", (config["head_dim"],)),
            (f"{prefix}.self_attn.k_norm.weight", (config["head_dim"],)),
            (f"{prefix}.self_attn.o_proj.weight", (h, q)),
            (f"{prefix}.post_attention_layernorm.weight", (h,)),
            (f"{prefix}.mlp.gate.weight", (e, h)),
            (f"{prefix}.mlp.experts.gate_up_proj.weight", (e, 2 * f, h)),
            (f"{prefix}.mlp.experts.down_proj.weight", (e, h, f)),
        ])
    if extra:
        tensors.append(("model.unmapped_auxiliary.weight", (h,)))
    return tensors


def _make_hfg(config=None, *, tied=False, extra=False, alter_shape: str | None = None, scope="hfr_header_observed"):
    config = config or _config(tied=tied)
    shapes = _hf_shapes(config, tied=tied, extra=extra)
    inventory = []
    offset = 0
    weight_map = {}
    tensor_manifest = []
    for name, shape in shapes:
        if name == alter_shape:
            shape = (shape[0] + 1, *shape[1:])
        size = 4
        for dimension in shape:
            size *= dimension
        inventory.append((name, "F32", shape, size, HFR_SHARD, offset, "f" * 64))
        weight_map[name] = HFR_SHARD
        tensor_manifest.append({
            "name": name,
            "dtype": "F32",
            "shape": list(shape),
            "shard": HFR_SHARD,
            "data_offsets": [offset, offset + size],
            "data_bytes": size,
        })
        offset += size
    # This fixture models a header-observed single shard. The reader binds the
    # whole index/header digest but does not claim the tensor payload was read.
    return HFModelGround(
        repository=REPOSITORY,
        revision=REVISION,
        configuration=config,
        tensor_inventory=tuple(inventory) if scope == "hfr_header_observed" else (),
        observation_scope=scope,
    )


def _gguf_shapes(config, *, tied=False, extra=False, omit: str | None = None, alter: str | None = None):
    h = config["hidden_size"]
    v = config["vocab_size"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    e = config["num_experts"]
    f = config["moe_intermediate_size"]
    tensors = [
        ("token_embd.weight", (h, v)),
        ("output_norm.weight", (h,)),
    ]
    if not tied:
        tensors.append(("output.weight", (h, v)))
    for layer in range(config["num_hidden_layers"]):
        prefix = f"blk.{layer}"
        tensors.extend([
            (f"{prefix}.attn_norm.weight", (h,)),
            (f"{prefix}.attn_q.weight", (h, q)),
            (f"{prefix}.attn_k.weight", (h, kv)),
            (f"{prefix}.attn_v.weight", (h, kv)),
            (f"{prefix}.attn_q_norm.weight", (config["head_dim"],)),
            (f"{prefix}.attn_k_norm.weight", (config["head_dim"],)),
            (f"{prefix}.attn_output.weight", (q, h)),
            (f"{prefix}.ffn_norm.weight", (h,)),
            (f"{prefix}.ffn_gate_inp.weight", (h, e)),
            (f"{prefix}.ffn_gate_exps.weight", (h, f, e)),
            (f"{prefix}.ffn_up_exps.weight", (h, f, e)),
            (f"{prefix}.ffn_down_exps.weight", (f, h, e)),
        ])
    if extra:
        tensors.append(("auxiliary.unmapped.weight", (h,)))
    if omit is not None:
        tensors = [entry for entry in tensors if entry[0] != omit]
    if alter is not None:
        tensors = [
            (name, (shape[0] + 1, *shape[1:]) if name == alter else shape)
            for name, shape in tensors
        ]
    return tensors


def _make_gguf(path: Path, *, config=None, tied=False, extra=False, omit=None, alter=None):
    config = config or _config(tied=tied)
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3moe")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("qwen3moe.block_count", 4, _u32(config["num_hidden_layers"])),
        _meta("qwen3moe.context_length", 4, _u32(config["max_position_embeddings"])),
        _meta("qwen3moe.embedding_length", 4, _u32(config["hidden_size"])),
        _meta("qwen3moe.feed_forward_length", 4, _u32(config["intermediate_size"])),
        _meta("qwen3moe.expert_feed_forward_length", 4, _u32(config["moe_intermediate_size"])),
        _meta("qwen3moe.expert_count", 4, _u32(config["num_experts"])),
        _meta("qwen3moe.expert_used_count", 4, _u32(config["num_experts_per_tok"])),
        _meta("qwen3moe.attention.head_count", 4, _u32(config["num_attention_heads"])),
        _meta("qwen3moe.attention.head_count_kv", 4, _u32(config["num_key_value_heads"])),
        _meta("qwen3moe.attention.key_length", 4, _u32(config["head_dim"])),
        _meta("qwen3moe.attention.value_length", 4, _u32(config["head_dim"])),
        _meta("qwen3moe.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", config["rms_norm_eps"])),
        _meta("qwen3moe.rope.freq_base", 6, struct.pack("<f", config["rope_theta"])),
        _meta("qwen3moe.hidden_activation", 8, _string(config["hidden_act"].encode())),
        _meta("qwen3moe.expert_weights_norm", 7, bytes([int(config["norm_topk_prob"])])),
        _meta("tokenizer.ggml.tokens", 9, _token_array(config["vocab_size"])),
    ]
    tensors = _gguf_shapes(config, tied=tied, extra=extra, omit=omit, alter=alter)
    offset = 0
    directory = []
    for name, shape in tensors:
        offset = (offset + 31) & ~31
        elements = 1
        for dimension in shape:
            elements *= dimension
        byte_length = elements * 4
        directory.append(_tensor(name, shape, 0, offset))
        offset += byte_length

    header = (
        b"GGUF"
        + _u32(3)
        + _u64(len(directory))
        + _u64(len(metadata))
        + b"".join(metadata)
        + b"".join(directory)
    )
    data_start = (len(header) + 31) & ~31
    data = bytes(offset)
    raw = header + bytes(data_start - len(header)) + data
    path.write_bytes(raw)
    ground = GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(raw).hexdigest(),
        expected_size_bytes=len(raw),
    )
    return ground


@pytest.fixture
def model_pair(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    gguf = _make_gguf(tmp_path / "qwen3moe.gguf", config=config)
    return config, hfg, gguf


def test_complete_qwen3moe_tensor_roles_match_hfr_and_native_gguf_names(model_pair):
    config, hfg, gguf = model_pair
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)

    assert crosswalk.tensor_roles_admitted
    assert len(crosswalk.role_records) == 3 + 12 * config["num_hidden_layers"]
    assert crosswalk.unmapped_hf_tensor_names == ()
    assert crosswalk.unmapped_gguf_tensor_names == ()
    descriptor = crosswalk.to_dict()
    assert descriptor["evidence_status"]["tensor_roles_admitted"] is True
    assert descriptor["evidence_status"]["semantic_model_ground_admitted"] is False
    assert descriptor["evidence_status"]["hfr_parameter_payloads_verified"] is False
    assert descriptor["evidence_status"]["gguf_parameter_payloads_compared_to_hfr"] is False
    assert descriptor["evidence_status"]["numerical_qualification"] == "not-performed"


def test_aggregated_expert_gate_up_is_split_into_exact_per_expert_source_segments(model_pair):
    _, _, gguf = model_pair
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, model_pair[1])
    records = {record["role"]: record for record in crosswalk.to_dict()["role_records"]}
    gate = records["layer.0.expert_gate"]
    up = records["layer.0.expert_up"]

    assert gate["hfr_source"]["name"] == up["hfr_source"]["name"]
    assert gate["source_slice"] == [0, 4]
    assert up["source_slice"] == [4, 8]
    assert gate["source_segment_order"] == "ascending-expert-index"
    assert len(gate["source_segments"]) == 3
    assert len(up["source_segments"]) == 3
    assert [item["offset_within_hfr_tensor"] for item in gate["source_segments"]] == [0, 256, 512]
    assert [item["offset_within_hfr_tensor"] for item in up["source_segments"]] == [128, 384, 640]
    assert all(item["byte_length"] == 128 for item in gate["source_segments"])
    assert gate["gguf_target"]["name"] == "blk.0.ffn_gate_exps.weight"
    assert up["gguf_target"]["name"] == "blk.0.ffn_up_exps.weight"


def test_config_only_hfg_is_insufficient_for_tensor_role_crosswalk(tmp_path):
    config = _config()
    hfg = _make_hfg(config, scope="config_only")
    gguf = _make_gguf(tmp_path / "qwen3moe.gguf", config=config)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="HFR header-observed"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)


def test_missing_required_hfr_tensor_refuses_instead_of_inventing_role(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    inventory = tuple(item for item in hfg.tensor_inventory if item[0] != "model.layers.0.self_attn.q_proj.weight")
    hfg = HFModelGround(
        hfg.repository, hfg.revision, config,
        tensor_inventory=inventory,
        observation_scope="hfr_header_observed",
    )
    gguf = _make_gguf(tmp_path / "qwen3moe.gguf", config=config)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="required HFR tensor is absent"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)


def test_target_shape_mismatch_refuses_tensor_role_mapping(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    gguf = _make_gguf(
        tmp_path / "wrong-shape.gguf",
        config=config,
        alter="blk.0.attn_q.weight",
    )
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="shape mismatch"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)


def test_unmapped_auxiliary_tensor_remains_explicit_and_prevents_complete_role_admission(tmp_path):
    config = _config()
    hfg = _make_hfg(config, extra=True)
    gguf = _make_gguf(tmp_path / "extra-gguf.gguf", config=config, extra=True)
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)

    assert not crosswalk.tensor_roles_admitted
    assert crosswalk.unmapped_hf_tensor_names == ("model.unmapped_auxiliary.weight",)
    assert crosswalk.unmapped_gguf_tensor_names == ("auxiliary.unmapped.weight",)
    assert crosswalk.to_dict()["evidence_status"]["tensor_role_crosswalk"] == "partial"


def test_loader_incompatible_dense_mlp_layer_is_refused(tmp_path):
    config = _config(dense_layer_step=2)
    hfg = _make_hfg(config)
    gguf = _make_gguf(tmp_path / "dense-layer.gguf", config=config)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="layer 0 is not MoE"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)


def test_hfr_inventory_with_overlapping_tensor_ranges_is_refused(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    inventory = list(hfg.tensor_inventory)
    first = inventory[0]
    second = inventory[1]
    inventory[1] = (
        second[0], second[1], second[2], second[3],
        second[4], first[5], second[6],
    )
    forged = HFModelGround(
        hfg.repository, hfg.revision, config,
        tensor_inventory=tuple(inventory),
        observation_scope="hfr_header_observed",
    )
    gguf = _make_gguf(tmp_path / "overlap.gguf", config=config)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="overlap"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, forged)


def test_expert_split_segment_offsets_are_rechecked_when_descriptor_is_constructed(model_pair):
    _, hfg, gguf = model_pair
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)
    records = [dict(record) for record in crosswalk.role_records]
    gate_index = next(i for i, record in enumerate(records) if record["role"] == "layer.0.expert_gate")
    gate = records[gate_index]
    gate["source_segments"] = [dict(segment) for segment in gate["source_segments"]]
    gate["source_segments"][0]["shard_data_offset"] += 1
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="expert split source segment geometry"):
        replace(crosswalk, role_records=tuple(records))


def test_aggregated_expert_source_shape_must_match_converter_split_contract(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    inventory = []
    gate_up_name = "model.layers.0.mlp.experts.gate_up_proj.weight"
    original_gate_up = next(item for item in hfg.tensor_inventory if item[0] == gate_up_name)
    growth = original_gate_up[2][0] * original_gate_up[2][2] * 4
    for name, dtype, shape, size, shard, offset, header_sha in hfg.tensor_inventory:
        if name == gate_up_name:
            inventory.append((name, dtype, (shape[0], shape[1] + 1, shape[2]), size + growth, shard, offset, header_sha))
        elif offset > original_gate_up[5]:
            inventory.append((name, dtype, shape, size, shard, offset + growth, header_sha))
        else:
            inventory.append((name, dtype, shape, size, shard, offset, header_sha))
    inventory = tuple(inventory)
    hfg = HFModelGround(
        hfg.repository, hfg.revision, config,
        tensor_inventory=inventory,
        observation_scope="hfr_header_observed",
    )
    gguf = _make_gguf(tmp_path / "qwen3moe.gguf", config=config)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="shape mismatch"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)


def test_tied_output_head_records_native_loader_duplicate_fallback(tmp_path):
    config = _config(tied=True)
    hfg = _make_hfg(config, tied=True)
    gguf = _make_gguf(tmp_path / "tied.gguf", config=config, tied=True)
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)
    output = next(record for record in crosswalk.to_dict()["role_records"] if record["role"] == "model.output_head")
    assert output["hfr_source"] is None
    assert output["gguf_target"] is None
    assert "duplicates token_embd" in output["shape_law"]
    assert crosswalk.tensor_roles_admitted
    assert crosswalk.to_dict()["evidence_status"]["semantic_model_ground_admitted"] is False


def test_tensor_roles_bind_exact_mws003_packed_snapshot_objects(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    path = tmp_path / "qwen3moe.gguf"
    gguf = _make_gguf(path, config=config)
    store = ComputationalObjectStore(_MemoryPages(), chunk_size=4096)
    snapshot = PackedGGUFWeightSnapshot.ingest(gguf, path, store)

    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(
        gguf,
        hfg,
        packed_snapshot=snapshot,
    )
    descriptor = crosswalk.to_dict()
    assert descriptor["packed_snapshot_identity"] == snapshot.identity
    assert descriptor["evidence_status"]["packed_snapshot_bound"] is True
    roles = {record["role"]: record for record in descriptor["role_records"]}
    target = roles["layer.0.query_projection"]["gguf_target"]
    assert target["packed_object_digest"] == snapshot.manifest_for("blk.0.attn_q.weight").content_digest
    assert descriptor["evidence_status"]["gguf_parameter_payloads_compared_to_hfr"] is False
    assert descriptor["evidence_status"]["dequantization_performed"] is False


def test_tensor_roles_refuse_packed_snapshot_from_another_gguf_source(tmp_path):
    config = _config()
    hfg = _make_hfg(config)
    path_a = tmp_path / "qwen3moe-a.gguf"
    path_b = tmp_path / "qwen3moe-b.gguf"
    gguf_a = _make_gguf(path_a, config=config)
    gguf_b = _make_gguf(path_b, config=config)
    store = ComputationalObjectStore(_MemoryPages(), chunk_size=4096)
    snapshot_b = PackedGGUFWeightSnapshot.ingest(gguf_b, path_b, store)
    with pytest.raises(GGUFTensorRoleCrosswalkRefused, match="different GGUF representation/source"):
        Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(
            gguf_a,
            hfg,
            packed_snapshot=snapshot_b,
        )


def test_tensor_role_descriptor_is_immutable_after_identity(model_pair):
    _, hfg, gguf = model_pair
    crosswalk = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)
    identity = crosswalk.identity
    with pytest.raises(TypeError):
        crosswalk.role_records[0]["role"] = "forged"
    assert crosswalk.identity == identity
