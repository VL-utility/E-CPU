"""Tests for selected Qwen3 GGUF geometry metadata and crosswalk relation rules."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import pytest

from mailcpu.gguf_hf_crosswalk import (
    FieldRelation,
    GGUFHFCrosswalkRefused,
    Qwen3GGUFHFCrosswalk,
    _relation,
    qwen3_gguf_hf_crosswalk,
)
from mailcpu.gguf_model_ground import GGUFGroundRefused, GGUFRepresentationGround


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(raw: bytes):
    return _u64(len(raw)) + raw


def _meta(key: str, value_type: int, payload: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + payload


def _gguf_qwen3(*, geometry: dict[str, tuple[int, bytes]] | None = None):
    geometry = geometry or {
        "block_count": (4, _u32(32)),
        "embedding_length": (4, _u32(4096)),
        "attention.head_count": (4, _u32(32)),
        "attention.head_count_kv": (4, _u32(8)),
        "attention.key_length": (4, _u32(128)),
        "attention.value_length": (4, _u32(128)),
        "feed_forward_length": (4, _u32(14336)),
        "context_length": (4, _u32(32768)),
        "attention.layer_norm_rms_epsilon": (6, struct.pack("<f", 1e-6)),
        "rope.freq_base": (6, struct.pack("<f", 1e6)),
    }
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("tokenizer.ggml.tokens", 9, _u32(8) + _u64(4) + b"".join(_string(x) for x in (b"a", b"b", b"c", b"d"))),
    ]
    for suffix, (value_type, payload) in geometry.items():
        metadata.append(_meta("qwen3." + suffix, value_type, payload))
    tensors = (
        _string(b"model.norm.weight") + _u32(1) + _u64(4) + _u32(0) + _u64(0)
    )
    header = b"GGUF" + _u32(3) + _u64(1) + _u64(len(metadata))
    header += b"".join(metadata) + tensors
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + bytes(64)


def _ground(path: Path, data: bytes):
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def test_qwen3_geometry_metadata_is_preserved_as_typed_values(tmp_path):
    data = _gguf_qwen3()
    ground = _ground(tmp_path / "qwen3.gguf", data)
    metadata = ground.selected_metadata
    assert ground.architecture == "qwen3"
    assert metadata["qwen3.block_count"] == 32
    assert metadata["qwen3.embedding_length"] == 4096
    assert metadata["qwen3.attention.head_count"] == 32
    assert metadata["qwen3.attention.head_count_kv"] == 8
    assert metadata["qwen3.attention.key_length"] == 128
    assert metadata["qwen3.attention.value_length"] == 128
    assert metadata["qwen3.feed_forward_length"] == 14336
    assert metadata["qwen3.context_length"] == 32768
    assert metadata["qwen3.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6, rel=1e-6)
    assert metadata["qwen3.rope.freq_base"] == pytest.approx(1e6, rel=1e-6)


def test_qwen3_geometry_requires_the_declared_gguf_metadata_type(tmp_path):
    data = _gguf_qwen3(geometry={
        "block_count": (6, struct.pack("<f", 32.0)),
    })
    with pytest.raises(GGUFGroundRefused, match="unsigned GGUF integer"):
        _ground(tmp_path / "bad-geometry.gguf", data)


def test_crosswalk_relation_distinguishes_verified_contradiction_and_unobservable():
    equal = _relation(
        field_name="hidden_size", hf_path="configuration.hidden_size",
        gguf_key="qwen3.embedding_length", hf_value=4096, gguf_value=4096,
        comparison="exact", note="equal",
    )
    mismatch = _relation(
        field_name="hidden_size", hf_path="configuration.hidden_size",
        gguf_key="qwen3.embedding_length", hf_value=4096, gguf_value=2048,
        comparison="exact", note="equal",
    )
    absent = _relation(
        field_name="rope_theta", hf_path="configuration.rope_theta",
        gguf_key="qwen3.rope.freq_base", hf_value=1e6, gguf_value=None,
        comparison="float32-tolerance", note="equal",
    )
    close = _relation(
        field_name="rms_norm_eps", hf_path="configuration.rms_norm_eps",
        gguf_key="qwen3.attention.layer_norm_rms_epsilon",
        hf_value=1e-6, gguf_value=1.0000003e-6,
        comparison="float32-tolerance", note="close",
    )
    assert equal.status == "verified"
    assert mismatch.status == "contradiction"
    assert absent.status == "unobservable"
    assert close.status == "verified"
    assert all(isinstance(item, FieldRelation) for item in (equal, mismatch, absent, close))


def test_crosswalk_evidence_identity_is_stable_and_immutable():
    supplied = {
        "schema": "mailcpu.gguf-hf-qwen3-crosswalk.v1",
        "family": "qwen3",
        "outcome": "PARTIAL",
        "relations": [{"field": "head_dim", "status": "unobservable"}],
        "claims": {"semantic_model_ground_admitted": False},
    }
    first = Qwen3GGUFHFCrosswalk(supplied)
    second = Qwen3GGUFHFCrosswalk(dict(supplied))
    assert first.identity == second.identity
    supplied["outcome"] = "GEOMETRY_MATCHED"
    assert first.outcome == "PARTIAL"
    assert first.identity == second.identity
    with pytest.raises(TypeError):
        first.evidence["outcome"] = "GEOMETRY_MATCHED"


def test_field_relation_rejects_unknown_status_and_comparison_rules():
    with pytest.raises(GGUFHFCrosswalkRefused, match="status"):
        FieldRelation("x", None, None, None, None, "maybe", "none", "unknown")
    with pytest.raises(GGUFHFCrosswalkRefused, match="comparison"):
        FieldRelation("x", None, None, None, None, "unobservable", "guess", "unknown")


def test_crosswalk_does_not_accept_architecture_strings_as_hf_grounds(tmp_path):
    ground = _ground(tmp_path / "qwen3.gguf", _gguf_qwen3())
    with pytest.raises(TypeError, match="HFModelGround"):
        qwen3_gguf_hf_crosswalk(ground, {"family": "qwen3", "configuration": {}})
