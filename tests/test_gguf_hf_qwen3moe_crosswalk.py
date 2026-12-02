"""Qwen3-MoE GGUF/HFG configuration correspondence remains evidence-graded."""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import pytest

from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.hf_model_ground import HFModelGround
from mailcpu.gguf_hf_qwen3moe_crosswalk import (
    GGUFSemanticCrosswalkRefused,
    Qwen3MoEGGUFHFCrosswalk,
)


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(value: bytes):
    return _u64(len(value)) + value


def _metadata(key: str, value_type: int, payload: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + payload


def _f32(value: float):
    return struct.pack("<f", value)


def _token_array(tokens: tuple[bytes, ...]):
    return _u32(8) + _u64(len(tokens)) + b"".join(_string(token) for token in tokens)


def _qwen3moe_gguf(
    *,
    architecture="qwen3moe",
    embedding_length=8,
    expert_count=4,
    expert_used_count=2,
    rms_epsilon=1e-6,
    rope_theta=1000000.0,
    vocabulary_count=4,
    hidden_activation: str | None = None,
    expert_weights_norm: bool | None = None,
    omit: str | None = None,
):
    values = [
        ("general.architecture", 8, _string(architecture.encode("ascii"))),
        ("general.alignment", 4, _u32(32)),
        ("qwen3moe.block_count", 4, _u32(2)),
        ("qwen3moe.context_length", 4, _u32(64)),
        ("qwen3moe.embedding_length", 4, _u32(embedding_length)),
        ("qwen3moe.feed_forward_length", 4, _u32(16)),
        ("qwen3moe.expert_feed_forward_length", 4, _u32(8)),
        ("qwen3moe.expert_count", 4, _u32(expert_count)),
        ("qwen3moe.expert_used_count", 4, _u32(expert_used_count)),
        ("qwen3moe.attention.head_count", 4, _u32(4)),
        ("qwen3moe.attention.head_count_kv", 4, _u32(2)),
        ("qwen3moe.attention.key_length", 4, _u32(2)),
        ("qwen3moe.attention.value_length", 4, _u32(2)),
        ("qwen3moe.attention.layer_norm_rms_epsilon", 6, _f32(rms_epsilon)),
        ("qwen3moe.rope.freq_base", 6, _f32(rope_theta)),
        ("tokenizer.ggml.tokens", 9, _token_array(tuple(f"tok{i}".encode() for i in range(vocabulary_count)))),
    ]
    if hidden_activation is not None:
        values.append((
            "qwen3moe.hidden_activation",
            8,
            _string(hidden_activation.encode("ascii")),
        ))
    if expert_weights_norm is not None:
        values.append((
            "qwen3moe.expert_weights_norm",
            7,
            bytes([int(expert_weights_norm)]),
        ))
    if omit is not None:
        values = [entry for entry in values if entry[0] != omit]

    tensor_name = _string(b"output_norm.weight")
    tensor = tensor_name + _u32(1) + _u64(8) + _u32(0) + _u64(0)
    payload = (
        b"GGUF"
        + _u32(3)
        + _u64(1)
        + _u64(len(values))
        + b"".join(_metadata(*entry) for entry in values)
        + tensor
    )
    data_start = (len(payload) + 31) & ~31
    return payload + bytes(data_start - len(payload)) + bytes(64)


def _hfg(
    *,
    model_type="qwen3_moe",
    hidden_size=8,
    num_experts=4,
    num_experts_per_tok=2,
):
    configuration = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "decoder_sparse_step": 1,
        "eos_token_id": 2,
        "head_dim": 2,
        "hidden_act": "silu",
        "hidden_size": hidden_size,
        "initializer_range": 0.02,
        "intermediate_size": 16,
        "max_position_embeddings": 64,
        "max_window_layers": 2,
        "mlp_only_layers": [],
        "model_type": model_type,
        "moe_intermediate_size": 8,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "output_router_logits": False,
        "rms_norm_eps": 1e-6,
        "rope_scaling": None,
        "rope_theta": 1_000_000.0,
        "router_aux_loss_coef": 0.001,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "transformers_version": "4.51.0",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": 4,
    }
    return HFModelGround(
        repository="Qwen/Qwen3-30B-A3B",
        revision="e187836637046dedaf8a1f27c91bf65c5175cc97",
        configuration=configuration,
        observation_scope="config_only",
    )


def _ground(path: Path, data: bytes):
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def test_qwen3moe_crosswalk_matches_observed_metadata_to_hfg_profile(tmp_path):
    data = _qwen3moe_gguf()
    gguf = _ground(tmp_path / "qwen3moe.gguf", data)
    hfg = _hfg()
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(gguf, hfg)

    descriptor = crosswalk.to_dict()
    assert descriptor["evidence_status"]["configuration_correspondence"] == "matched"
    assert descriptor["evidence_status"]["semantic_model_ground_admitted"] is False
    assert descriptor["evidence_status"]["tokenizer_semantics_admitted"] is False
    assert descriptor["hfg"]["observation_scope"] == "config_only"
    assert descriptor["hfg"]["raw_configuration_file_authenticated"] is False
    assert len(crosswalk.correspondences) == 14
    assert crosswalk.vocabulary_count == 4
    assert len(crosswalk.identity) == 64


def test_qwen3moe_crosswalk_accepts_float32_rounding_with_explicit_tolerance(tmp_path):
    data = _qwen3moe_gguf(rms_epsilon=1e-6, rope_theta=1_000_000.0)
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(
        _ground(tmp_path / "qwen3moe.gguf", data),
        _hfg(),
    )
    floats = [item for item in crosswalk.correspondences if item["comparison"] == "bounded-float"]
    assert len(floats) == 2
    assert all(item["absolute_difference"] <= item["absolute_tolerance"] for item in floats)


def test_optional_expert_weights_norm_metadata_is_compared_when_present(tmp_path):
    data = _qwen3moe_gguf(expert_weights_norm=True)
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(
        _ground(tmp_path / "normalized.gguf", data),
        _hfg(),
    )
    assert any(
        item["hfg_configuration_key"] == "norm_topk_prob"
        for item in crosswalk.correspondences
    )
    assert not any(
        "norm_topk_prob" in item
        for item in crosswalk.to_dict()["unresolved_semantics"]
    )

    wrong = _qwen3moe_gguf(expert_weights_norm=False)
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="expert_weights_norm"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "not-normalized.gguf", wrong),
            _hfg(),
        )


def test_optional_hidden_activation_is_compared_when_present(tmp_path):
    data = _qwen3moe_gguf(hidden_activation="silu")
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(
        _ground(tmp_path / "silu.gguf", data),
        _hfg(),
    )
    assert any(
        item["hfg_configuration_key"] == "hidden_act"
        for item in crosswalk.correspondences
    )

    wrong = _qwen3moe_gguf(hidden_activation="gelu")
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="hidden_activation"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "gelu.gguf", wrong),
            _hfg(),
        )


def test_absent_expert_weights_norm_remains_explicitly_unresolved(tmp_path):
    data = _qwen3moe_gguf()
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(
        _ground(tmp_path / "no-norm-policy.gguf", data),
        _hfg(),
    )
    assert any(
        "norm_topk_prob" in item
        for item in crosswalk.to_dict()["unresolved_semantics"]
    )


def test_crosswalk_correspondence_records_are_immutable_after_identity(tmp_path):
    data = _qwen3moe_gguf(hidden_activation="silu", expert_weights_norm=True)
    crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(
        _ground(tmp_path / "immutable.gguf", data),
        _hfg(),
    )
    identity = crosswalk.identity
    with pytest.raises(TypeError):
        crosswalk.correspondences[0]["observed_value"] = -1
    assert crosswalk.identity == identity


def test_crosswalk_rejects_float_metadata_that_exceeds_f32_rounding_tolerance(tmp_path):
    data = _qwen3moe_gguf(rope_theta=1_000_000.5)
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="configuration mismatch"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "rope-mismatch.gguf", data),
            _hfg(),
        )


def test_selected_gguf_float_metadata_refuses_non_finite_values(tmp_path):
    data = _qwen3moe_gguf(rms_epsilon=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        _ground(tmp_path / "nan.gguf", data)


def test_selected_gguf_boolean_metadata_refuses_non_boolean_encodings(tmp_path):
    data = _qwen3moe_gguf(expert_weights_norm=2)
    with pytest.raises(ValueError, match="exactly 0 or 1"):
        _ground(tmp_path / "invalid-bool.gguf", data)


def test_crosswalk_refuses_architecture_aliases_without_exact_qwen3moe_identity(tmp_path):
    data = _qwen3moe_gguf(architecture="qwen3")
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="architecture"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "wrong-arch.gguf", data),
            _hfg(),
        )


def test_crosswalk_refuses_hfg_family_mismatch(tmp_path):
    data = _qwen3moe_gguf()
    hfg = _hfg(model_type="qwen3")
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="HFG family"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "qwen3moe.gguf", data),
            hfg,
        )


def test_crosswalk_refuses_any_missing_required_gguf_semantic_field(tmp_path):
    data = _qwen3moe_gguf(omit="qwen3moe.expert_used_count")
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="required GGUF metadata key is absent"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "missing.gguf", data),
            _hfg(),
        )


def test_crosswalk_refuses_integer_configuration_disagreement(tmp_path):
    data = _qwen3moe_gguf(embedding_length=16)
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="configuration mismatch"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "mismatch.gguf", data),
            _hfg(),
        )


def test_crosswalk_refuses_float_configuration_disagreement(tmp_path):
    data = _qwen3moe_gguf(rms_epsilon=1e-4)
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="configuration mismatch"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "mismatch-float.gguf", data),
            _hfg(),
        )


def test_crosswalk_refuses_vocabulary_count_disagreement(tmp_path):
    data = _qwen3moe_gguf(vocabulary_count=3)
    with pytest.raises(GGUFSemanticCrosswalkRefused, match="vocabulary count"):
        Qwen3MoEGGUFHFCrosswalk.from_grounds(
            _ground(tmp_path / "bad-vocab.gguf", data),
            _hfg(),
        )
