"""Qwen3 operator-role names/shapes are derived from HFG and GGUF evidence."""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import Mock
import struct

import pytest

from mailcpu.gguf_hf_crosswalk import qwen3_gguf_hf_crosswalk
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.hf_model_ground import HFModelGround
from mailcpu.qwen3_tensor_role_ground import (
    Qwen3TensorRoleGround,
    Qwen3TensorRoleGroundRefused,
)


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(raw: bytes):
    return _u64(len(raw)) + raw


def _meta(key: str, value_type: int, payload: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + payload


def _tensor(name: str, dims: tuple[int, ...], offset: int):
    return (
        _string(name.encode("utf-8"))
        + _u32(len(dims))
        + b"".join(_u64(d) for d in dims)
        + _u32(0)
        + _u64(offset)
    )


def _qwen3_config(*, tie_word_embeddings=False):
    return {
        "model_type": "qwen3",
        "hidden_size": 4,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 8,
        "max_position_embeddings": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "tie_word_embeddings": tie_word_embeddings,
    }


def _roles(*, output=True, wrong_shape: str | None = None):
    roles = [
        ("token_embd.weight", (4, 8)),
        ("output_norm.weight", (4,)),
        ("blk.0.attn_norm.weight", (4,)),
        ("blk.0.attn_q.weight", (4, 4)),
        ("blk.0.attn_k.weight", (4, 2)),
        ("blk.0.attn_v.weight", (4, 2)),
        ("blk.0.attn_output.weight", (4, 4)),
        ("blk.0.attn_q_norm.weight", (2,)),
        ("blk.0.attn_k_norm.weight", (2,)),
        ("blk.0.ffn_norm.weight", (4,)),
        ("blk.0.ffn_gate.weight", (4, 8)),
        ("blk.0.ffn_up.weight", (4, 8)),
        ("blk.0.ffn_down.weight", (8, 4)),
    ]
    if output:
        roles.append(("output.weight", (4, 8)))
    if wrong_shape:
        roles = [
            (name, (3,) if name == wrong_shape else dims)
            for name, dims in roles
        ]
    return roles


def _gguf(roles=None):
    config = _qwen3_config()
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("tokenizer.ggml.tokens", 9, _u32(8) + _u64(8) + b"".join(_string(f"t{i}".encode()) for i in range(8))),
        _meta("qwen3.block_count", 4, _u32(config["num_hidden_layers"])),
        _meta("qwen3.embedding_length", 4, _u32(config["hidden_size"])),
        _meta("qwen3.attention.head_count", 4, _u32(config["num_attention_heads"])),
        _meta("qwen3.attention.head_count_kv", 4, _u32(config["num_key_value_heads"])),
        _meta("qwen3.attention.key_length", 4, _u32(config["head_dim"])),
        _meta("qwen3.attention.value_length", 4, _u32(config["head_dim"])),
        _meta("qwen3.feed_forward_length", 4, _u32(config["intermediate_size"])),
        _meta("qwen3.context_length", 4, _u32(config["max_position_embeddings"])),
        _meta("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", config["rms_norm_eps"])),
        _meta("qwen3.rope.freq_base", 6, struct.pack("<f", config["rope_theta"])),
    ]
    roles = roles or _roles()
    # All F32 tensor payloads are aligned at 32-byte boundaries; the fixture
    # stores only enough opaque bytes to satisfy the tensor directory extents.
    tensor_records = bytearray()
    cursor = 0
    descriptors = []
    for name, dims in roles:
        cursor = (cursor + 31) & ~31
        descriptors.append((name, dims, cursor))
        count = 1
        for dimension in dims:
            count *= dimension
        cursor += count * 4
    header = b"GGUF" + _u32(3) + _u64(len(descriptors)) + _u64(len(metadata))
    header += b"".join(metadata)
    header += b"".join(_tensor(name, dims, offset) for name, dims, offset in descriptors)
    data_start = (len(header) + 31) & ~31
    return header + bytes(data_start - len(header)) + bytes(cursor + 32)


def _ground(path: Path, data: bytes):
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def _hf(config=None):
    # A spec-backed Mock keeps the test focused on the typed HFG public surface;
    # production callers must supply a real, source-pinned HFModelGround.
    hf = Mock(spec=HFModelGround)
    config = config or _qwen3_config()
    hf.family = "qwen3"
    hf.configuration = config
    hf.descriptor_digest = "a" * 64
    hf.repository = "Qwen/Qwen3-0.6B"
    hf.revision = "1" * 40
    hf.observation_scope = "configuration-only"
    hf.to_dict.return_value = {
        "family": "qwen3",
        "repository": "Qwen/Qwen3-0.6B",
        "revision": "1" * 40,
        "configuration": config,
    }
    return hf


def test_qwen3_role_ground_matches_required_names_and_ggml_order_shapes(tmp_path):
    gguf = _ground(tmp_path / "qwen3.gguf", _gguf())
    hf = _hf()
    crosswalk = qwen3_gguf_hf_crosswalk(gguf, hf)
    assert crosswalk.outcome == "GEOMETRY_MATCHED"

    role_ground = Qwen3TensorRoleGround.build(gguf, hf)
    assert role_ground.evidence["outcome"] == "ROLE_SHAPES_MATCHED"
    assert role_ground.evidence["claims"]["operator_semantics_verified"] is False
    assert role_ground.evidence["claims"]["packed_values_dequantized"] is False
    assert role_ground.evidence["claims"]["numerical_equivalence_verified"] is False
    assert not role_ground.evidence["contradictory_roles"]
    assert "query_projection" in role_ground.evidence["verified_roles"]
    assert "mlp_down_projection" in role_ground.evidence["verified_roles"]


def test_qwen3_role_ground_reports_shape_contradictions(tmp_path):
    gguf = _ground(
        tmp_path / "wrong-q-shape.gguf",
        _gguf(roles=_roles(wrong_shape="blk.0.attn_q.weight")),
    )
    hf = _hf()
    role_ground = Qwen3TensorRoleGround.build(gguf, hf)
    assert role_ground.evidence["outcome"] == "CONTRADICTED"
    assert "query_projection" in role_ground.evidence["contradictory_roles"]


def test_qwen3_tied_output_absence_remains_unobservable_not_assumed(tmp_path):
    config = _qwen3_config(tie_word_embeddings=True)
    gguf = _ground(tmp_path / "tied.gguf", _gguf(roles=_roles(output=False)))
    role_ground = Qwen3TensorRoleGround.build(gguf, _hf(config))
    assert role_ground.evidence["outcome"] == "ROLE_SHAPES_MATCHED"
    assert "language_model_head" in role_ground.evidence["unobservable_roles"]
    assert role_ground.evidence["tie_policy_evidence"]["status"] == "unobservable"


def test_qwen3_operator_role_ground_requires_hfg002_geometry_match(tmp_path):
    gguf = _ground(
        tmp_path / "mismatch.gguf",
        _gguf(roles=_roles(wrong_shape="blk.0.attn_q.weight")),
    )
    # The GGUF representation is valid but HFG-002 must reject its observed
    # q-projection shape only through the tensor-role layer; configuration
    # geometry remains independently identical.
    crosswalk = qwen3_gguf_hf_crosswalk(gguf, _hf())
    assert crosswalk.outcome == "GEOMETRY_MATCHED"
    role_ground = Qwen3TensorRoleGround.build(gguf, _hf())
    assert role_ground.evidence["outcome"] == "CONTRADICTED"


def test_role_ground_identity_is_verified_against_immutable_evidence(tmp_path):
    gguf = _ground(tmp_path / "qwen3.gguf", _gguf())
    hf = _hf()
    role_ground = Qwen3TensorRoleGround.build(gguf, hf)
    assert len(role_ground.identity) == 64
    assert role_ground.to_dict()["identity"] == role_ground.identity
    with pytest.raises(Qwen3TensorRoleGroundRefused, match="identity"):
        Qwen3TensorRoleGround(role_ground.evidence, "0" * 64)


def test_role_ground_rejects_boolean_or_overflowing_hf_dimensions(tmp_path):
    gguf = _ground(tmp_path / "qwen3.gguf", _gguf())
    for field, value in (
        ("hidden_size", True),
        ("num_attention_heads", 1 << 63),
        ("head_dim", (1 << 63) - 1),
    ):
        config = _qwen3_config()
        config[field] = value
        with pytest.raises(Qwen3TensorRoleGroundRefused):
            Qwen3TensorRoleGround.build(gguf, _hf(config))


def test_role_ground_rejects_non_qwen3_hfg_family(tmp_path):
    gguf = _ground(tmp_path / "qwen3.gguf", _gguf())
    config = _qwen3_config()
    config["model_type"] = "qwen3_moe"
    hf = _hf(config)
    hf.family = "qwen3_moe"
    with pytest.raises(Qwen3TensorRoleGroundRefused, match="dense Qwen3"):
        Qwen3TensorRoleGround.build(gguf, hf)


def test_role_ground_binds_optional_packed_snapshot_to_same_representation(tmp_path):
    gguf = _ground(tmp_path / "qwen3.gguf", _gguf())
    snapshot = Mock(spec=object)
    # The public snapshot contract is checked by type; an arbitrary object must
    # not be accepted merely because it advertises a matching digest.
    with pytest.raises(TypeError, match="PackedGGUFWeightSnapshot"):
        Qwen3TensorRoleGround.build(gguf, _hf(), packed_snapshot=snapshot)
