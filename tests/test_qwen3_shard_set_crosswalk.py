"""Dense-Qwen3 configuration correspondence over complete GGUF shard sets."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from unittest.mock import Mock

import pytest

from mailcpu.gguf_hf_crosswalk import (
    GGUFHFCrosswalkRefused,
    qwen3_gguf_shard_set_hf_crosswalk,
)
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.gguf_shard_set import GGUFShardSetGround
from mailcpu.hf_model_ground import HFModelGround


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _string(value: bytes) -> bytes:
    return _u64(len(value)) + value


def _meta(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _gguf_bytes(
    *,
    split_no: int,
    tensor_name: str,
    tokenizer_values: tuple[bytes, ...],
    note: bytes,
    context_length: int = 16,
    include_context: bool = True,
) -> bytes:
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("split.no", 2, struct.pack("<H", split_no)),
        _meta("split.count", 2, struct.pack("<H", 2)),
        _meta("qwen3.block_count", 4, _u32(1)),
        _meta("qwen3.embedding_length", 4, _u32(4)),
        _meta("qwen3.feed_forward_length", 4, _u32(8)),
        _meta("qwen3.attention.head_count", 4, _u32(2)),
        _meta("qwen3.attention.head_count_kv", 4, _u32(1)),
        _meta("qwen3.attention.key_length", 4, _u32(2)),
        _meta("qwen3.attention.value_length", 4, _u32(2)),
        _meta("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _meta("qwen3.rope.freq_base", 6, struct.pack("<f", 1e6)),
        _meta("vendor.shard_note", 8, _string(note)),
    ]
    if include_context:
        metadata.append(_meta("qwen3.context_length", 4, _u32(context_length)))
    token_array = _u32(8) + _u64(len(tokenizer_values))
    token_array += b"".join(_string(value) for value in tokenizer_values)
    metadata.append(_meta("tokenizer.ggml.tokens", 9, token_array))

    tensor = (
        _string(tensor_name.encode("utf-8"))
        + _u32(1)
        + _u64(4)
        + _u32(0)
        + _u64(0)
    )
    header = b"GGUF" + _u32(3) + _u64(1) + _u64(len(metadata))
    header += b"".join(metadata) + tensor
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + bytes(64)


def _ground(path: Path, **kwargs) -> GGUFRepresentationGround:
    data = _gguf_bytes(**kwargs)
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def _hf(*, hidden_size: int = 4, context_length: int = 16) -> HFModelGround:
    config = {
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "vocab_size": 4,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 8,
        "max_position_embeddings": context_length,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
    }
    hf = Mock(spec=HFModelGround)
    hf.family = "qwen3"
    hf.configuration = config
    hf.descriptor_digest = hashlib.sha256(repr(config).encode()).hexdigest()
    hf.repository = "Qwen/Qwen3-0.6B"
    hf.revision = "1" * 40
    hf.observation_scope = "configuration-only"
    return hf


def _complete_set(tmp_path: Path) -> GGUFShardSetGround:
    # Token bytes, header lengths, and array offsets intentionally differ.
    # Only common ARRAY element type/count are structurally observed here.
    shard0 = _ground(
        tmp_path / "part-0.gguf",
        split_no=0,
        tensor_name="blk.0.attn_q.weight",
        tokenizer_values=(b"a", b"bb", b"ccc", b"dddd"),
        note=b"x",
    )
    shard1 = _ground(
        tmp_path / "part-1.gguf",
        split_no=1,
        tensor_name="token_embd.weight",
        tokenizer_values=(b"token-one", b"token-two", b"token-three", b"token-four"),
        note=b"a longer shard-specific header record",
    )
    return GGUFShardSetGround.from_grounds((shard1, shard0))


def test_qwen3_shard_set_geometry_matches_hfg_and_binds_all_sources(tmp_path):
    shards = _complete_set(tmp_path)
    crosswalk = qwen3_gguf_shard_set_hf_crosswalk(shards, _hf())
    evidence = crosswalk.to_dict()

    assert crosswalk.outcome == "GEOMETRY_MATCHED"
    assert evidence["gguf_shard_set"]["representation_digest"] == shards.descriptor_digest
    assert evidence["gguf_shard_set"]["shard_count"] == 2
    assert len(evidence["gguf_shard_set"]["shards"]) == 2
    assert evidence["claims"]["configuration_geometry_matched"] is True
    assert evidence["claims"]["tokenizer_array_structure_matched"] is True
    assert evidence["claims"]["tokenizer_payloads_compared_across_shards"] is False
    assert evidence["claims"]["tokenizer_semantics_verified"] is False
    assert evidence["claims"]["weight_payloads_verified"] is False
    assert evidence["claims"]["numerical_equivalence_verified"] is False


def test_qwen3_shard_set_crosswalk_refuses_hfg_geometry_mismatch(tmp_path):
    shards = _complete_set(tmp_path)
    with pytest.raises(GGUFHFCrosswalkRefused, match="geometry mismatch"):
        qwen3_gguf_shard_set_hf_crosswalk(shards, _hf(hidden_size=8))


def test_qwen3_shard_set_crosswalk_requires_metadata_common_to_every_shard(tmp_path):
    shard0 = _ground(
        tmp_path / "part-0.gguf",
        split_no=0,
        tensor_name="blk.0.attn_q.weight",
        tokenizer_values=(b"a", b"b", b"c", b"d"),
        note=b"0",
        include_context=True,
    )
    shard1 = _ground(
        tmp_path / "part-1.gguf",
        split_no=1,
        tensor_name="token_embd.weight",
        tokenizer_values=(b"a", b"b", b"c", b"d"),
        note=b"1",
        include_context=False,
    )
    shards = GGUFShardSetGround.from_grounds((shard0, shard1))

    with pytest.raises(GGUFHFCrosswalkRefused, match="context_length"):
        qwen3_gguf_shard_set_hf_crosswalk(shards, _hf())


def test_qwen3_shard_set_crosswalk_identity_changes_with_any_shard_source(tmp_path):
    first = _complete_set(tmp_path)
    first_identity = qwen3_gguf_shard_set_hf_crosswalk(first, _hf()).identity

    changed0 = _ground(
        tmp_path / "changed-part-0.gguf",
        split_no=0,
        tensor_name="blk.0.attn_q.weight",
        tokenizer_values=(b"a", b"bb", b"ccc", b"dddd"),
        note=b"x",
    )
    changed1 = _ground(
        tmp_path / "changed-part-1.gguf",
        split_no=1,
        tensor_name="token_embd.weight",
        tokenizer_values=(b"token-one", b"token-two", b"token-three", b"token-four"),
        note=b"a longer shard-specific header record changed",
    )
    second = GGUFShardSetGround.from_grounds((changed0, changed1))
    second_identity = qwen3_gguf_shard_set_hf_crosswalk(second, _hf()).identity

    assert first_identity != second_identity
