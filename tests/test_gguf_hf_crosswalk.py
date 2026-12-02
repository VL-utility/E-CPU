"""Shared dense-Qwen3 GGUF/HFG geometry crosswalk tests."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from unittest.mock import Mock

import pytest

from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.gguf_hf_crosswalk import (
    GGUFHFCrosswalkRefused,
    qwen3_gguf_hf_crosswalk,
)
from mailcpu.hf_model_ground import HFModelGround


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(raw: bytes):
    return _u64(len(raw)) + raw


def _meta(key: str, value_type: int, value: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _gguf(
    path: Path,
    *,
    hidden_size=4,
    vocab_size=8,
    layer_count=1,
    head_count=2,
    kv_head_count=1,
    head_dim=2,
    intermediate_size=8,
    context_length=16,
    rms_epsilon=1e-6,
    rope_theta=1e6,
    token_count=8,
    architecture="qwen3",
):
    metadata = [
        _meta("general.architecture", 8, _string(architecture.encode("ascii"))),
        _meta("general.alignment", 4, _u32(32)),
        _meta("qwen3.block_count", 4, _u32(layer_count)),
        _meta("qwen3.context_length", 4, _u32(context_length)),
        _meta("qwen3.embedding_length", 4, _u32(hidden_size)),
        _meta("qwen3.feed_forward_length", 4, _u32(intermediate_size)),
        _meta("qwen3.attention.head_count", 4, _u32(head_count)),
        _meta("qwen3.attention.head_count_kv", 4, _u32(kv_head_count)),
        _meta("qwen3.attention.key_length", 4, _u32(head_dim)),
        _meta("qwen3.attention.value_length", 4, _u32(head_dim)),
        _meta("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", rms_epsilon)),
        _meta("qwen3.rope.freq_base", 6, struct.pack("<f", rope_theta)),
        _meta(
            "tokenizer.ggml.tokens",
            9,
            _u32(8) + _u64(token_count) + b"".join(_string(f"t{i}".encode()) for i in range(token_count)),
        ),
    ]
    tensor_name = _string(b"output_norm.weight")
    tensor = tensor_name + _u32(1) + _u64(hidden_size) + _u32(0) + _u64(0)
    header = b"GGUF" + _u32(3) + _u64(1) + _u64(len(metadata))
    header += b"".join(metadata) + tensor
    data_start = (len(header) + 31) & ~31
    data = header + bytes(data_start - len(header)) + bytes(hidden_size * 4)
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def _hfg(
    *,
    family="qwen3",
    model_type="qwen3",
    hidden_size=4,
    vocab_size=8,
    layer_count=1,
    head_count=2,
    kv_head_count=1,
    head_dim=2,
    intermediate_size=8,
    context_length=16,
    rms_epsilon=1e-6,
    rope_theta=1e6,
):
    configuration = {
        "model_type": model_type,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "num_hidden_layers": layer_count,
        "num_attention_heads": head_count,
        "num_key_value_heads": kv_head_count,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "max_position_embeddings": context_length,
        "rms_norm_eps": rms_epsilon,
        "rope_theta": rope_theta,
    }
    hfg = Mock(spec=HFModelGround)
    hfg.family = family
    hfg.configuration = configuration
    hfg.descriptor_digest = hashlib.sha256(repr(configuration).encode()).hexdigest()
    hfg.repository = "Qwen/Qwen3-0.6B"
    hfg.revision = "1" * 40
    hfg.observation_scope = "configuration-only"
    return hfg


def test_dense_qwen3_selected_metadata_and_hfg_geometry_match(tmp_path):
    gguf = _gguf(tmp_path / "qwen3.gguf")
    hfg = _hfg()
    assert gguf.selected_metadata["qwen3.block_count"] == 1
    assert gguf.selected_metadata["qwen3.embedding_length"] == 4
    assert gguf.selected_metadata["qwen3.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-6)
    assert gguf.selected_metadata["qwen3.rope.freq_base"] == pytest.approx(1e6)

    crosswalk = qwen3_gguf_hf_crosswalk(gguf, hfg)
    descriptor = crosswalk.to_dict()
    assert crosswalk.outcome == "GEOMETRY_MATCHED"
    assert descriptor["claims"]["configuration_geometry_matched"] is True
    assert descriptor["claims"]["tensor_roles_mapped"] is False
    assert descriptor["claims"]["numerical_equivalence_verified"] is False
    assert descriptor["hfg"]["observation_scope"] == "configuration-only"
    assert descriptor["hfg"]["raw_configuration_file_authenticated"] is False


@pytest.mark.parametrize(
    ("gguf_field", "gguf_value", "config_field", "config_value"),
    [
        ("hidden_size", 8, "hidden_size", 4),
        ("layer_count", 2, "num_hidden_layers", 1),
        ("head_count", 4, "num_attention_heads", 2),
        ("token_count", 7, "vocab_size", 8),
        ("rope_theta", 1e5, "rope_theta", 1e6),
        ("rms_epsilon", 1e-4, "rms_norm_eps", 1e-6),
    ],
)
def test_dense_qwen3_crosswalk_refuses_mismatched_fields(
    tmp_path, gguf_field, gguf_value, config_field, config_value
):
    gguf = _gguf(tmp_path / f"{gguf_field}.gguf", **{gguf_field: gguf_value})
    config = {config_field: config_value}
    with pytest.raises(GGUFHFCrosswalkRefused):
        qwen3_gguf_hf_crosswalk(gguf, _hfg(**config))


def test_dense_qwen3_crosswalk_refuses_architecture_alias_or_wrong_hfg_family(tmp_path):
    bad_gguf = _gguf(tmp_path / "wrong-gguf.gguf", architecture="qwen3moe")
    with pytest.raises(GGUFHFCrosswalkRefused, match="dense qwen3"):
        qwen3_gguf_hf_crosswalk(bad_gguf, _hfg())

    good_gguf = _gguf(tmp_path / "good.gguf")
    with pytest.raises(GGUFHFCrosswalkRefused, match="dense qwen3"):
        qwen3_gguf_hf_crosswalk(good_gguf, _hfg(family="qwen3_moe", model_type="qwen3_moe"))


def test_dense_qwen3_crosswalk_binds_exact_representation_and_hfg_identity(tmp_path):
    gguf = _gguf(tmp_path / "qwen3.gguf")
    hfg = _hfg()
    first = qwen3_gguf_hf_crosswalk(gguf, hfg)
    second = qwen3_gguf_hf_crosswalk(gguf, hfg)
    assert first.identity == second.identity
    assert first.to_dict()["gguf"]["representation_digest"] == gguf.descriptor_digest
    assert first.to_dict()["hfg"]["descriptor_digest"] == hfg.descriptor_digest
    assert first.to_dict()["source_mapping"]["revision"] == "ee4671584cbb7da8a281e7ee846c61083fb63f58"
