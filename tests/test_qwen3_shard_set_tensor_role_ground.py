"""Dense-Qwen3 tensor-role and shard-address mapping for GGUF shard sets."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from unittest.mock import Mock

import pytest

from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.gguf_shard_set import GGUFShardSetGround
from mailcpu.hf_model_ground import HFModelGround
from mailcpu.qwen3_shard_set_tensor_role_ground import (
    Qwen3ShardSetTensorRoleGround,
    Qwen3ShardSetTensorRoleGroundRefused,
)


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _string(value: bytes) -> bytes:
    return _u64(len(value)) + value


def _meta(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _config(*, tie_word_embeddings: bool = False) -> dict:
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


def _hf(*, tie_word_embeddings: bool = False) -> HFModelGround:
    config = _config(tie_word_embeddings=tie_word_embeddings)
    hf = Mock(spec=HFModelGround)
    hf.family = "qwen3"
    hf.configuration = config
    hf.descriptor_digest = hashlib.sha256(repr(config).encode()).hexdigest()
    hf.repository = "Qwen/Qwen3-0.6B"
    hf.revision = "1" * 40
    hf.observation_scope = "configuration-only"
    return hf


def _role_entries(*, omit_output: bool = False, wrong_query_shape: bool = False):
    roles = [
        ("token_embd.weight", (4, 8)),
        ("output_norm.weight", (4,)),
        ("blk.0.attn_norm.weight", (4,)),
        ("blk.0.attn_q.weight", (3, 4) if wrong_query_shape else (4, 4)),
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
    if not omit_output:
        roles.append(("output.weight", (4, 8)))
    return roles


def _gguf_bytes(
    *,
    split_no: int,
    tensors: list[tuple[str, tuple[int, ...]]],
    token_values: tuple[bytes, ...],
    header_note: bytes,
) -> bytes:
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("split.no", 2, struct.pack("<H", split_no)),
        _meta("split.count", 2, struct.pack("<H", 2)),
        _meta("qwen3.block_count", 4, _u32(1)),
        _meta("qwen3.context_length", 4, _u32(16)),
        _meta("qwen3.embedding_length", 4, _u32(4)),
        _meta("qwen3.feed_forward_length", 4, _u32(8)),
        _meta("qwen3.attention.head_count", 4, _u32(2)),
        _meta("qwen3.attention.head_count_kv", 4, _u32(1)),
        _meta("qwen3.attention.key_length", 4, _u32(2)),
        _meta("qwen3.attention.value_length", 4, _u32(2)),
        _meta("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _meta("qwen3.rope.freq_base", 6, struct.pack("<f", 1e6)),
        _meta("vendor.shard_note", 8, _string(header_note)),
    ]
    token_array = _u32(8) + _u64(len(token_values))
    token_array += b"".join(_string(item) for item in token_values)
    metadata.append(_meta("tokenizer.ggml.tokens", 9, token_array))

    tensor_records = []
    position = 0
    end = 0
    for name, dimensions in tensors:
        offset = position * 256
        record = (
            _string(name.encode("utf-8"))
            + _u32(len(dimensions))
            + b"".join(_u64(dimension) for dimension in dimensions)
            + _u32(0)
            + _u64(offset)
        )
        tensor_records.append(record)
        size = 4
        for dimension in dimensions:
            size *= dimension
        end = max(end, offset + size)
        position += 1

    header = b"GGUF" + _u32(3) + _u64(len(tensors)) + _u64(len(metadata))
    header += b"".join(metadata) + b"".join(tensor_records)
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + bytes(end + 32)


def _ground(path: Path, data: bytes) -> GGUFRepresentationGround:
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def _shard_set(
    tmp_path: Path,
    *,
    omit_output: bool = False,
    wrong_query_shape: bool = False,
) -> GGUFShardSetGround:
    roles = _role_entries(
        omit_output=omit_output,
        wrong_query_shape=wrong_query_shape,
    )
    shard0_names = {
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
    }
    shard0_roles = [item for item in roles if item[0] in shard0_names]
    shard1_roles = [item for item in roles if item[0] not in shard0_names]
    token_values0 = tuple(f"token-{i}".encode() for i in range(8))
    token_values1 = tuple(f"shard-one-long-token-{i}".encode() for i in range(8))
    shard0 = _ground(
        tmp_path / "model-00001-of-00002.gguf",
        _gguf_bytes(
            split_no=0,
            tensors=shard0_roles,
            token_values=token_values0,
            header_note=b"small",
        ),
    )
    shard1 = _ground(
        tmp_path / "model-00002-of-00002.gguf",
        _gguf_bytes(
            split_no=1,
            tensors=shard1_roles,
            token_values=token_values1,
            header_note=b"a significantly longer shard-local metadata record",
        ),
    )
    return GGUFShardSetGround.from_grounds((shard1, shard0))


def test_qwen3_roles_resolve_across_all_shards_and_preserve_source_addresses(tmp_path):
    shards = _shard_set(tmp_path)
    role_ground = Qwen3ShardSetTensorRoleGround.build(shards, _hf())
    evidence = role_ground.to_dict()

    assert evidence["outcome"] == "ROLE_SHAPES_MATCHED"
    assert evidence["required_role_shapes_verified"] is True
    assert evidence["claims"]["tensor_names_and_shapes_mapped"] is True
    assert evidence["claims"]["every_observed_role_binds_exact_source_shard"] is True
    assert evidence["claims"]["operator_semantics_verified"] is False
    assert evidence["claims"]["parameter_values_verified"] is False
    assert evidence["claims"]["tokenizer_semantics_verified"] is False
    assert evidence["claims"]["numerical_equivalence_verified"] is False

    roles = {item["gguf_tensor"]: item for item in evidence["roles"]}
    token_address = roles["token_embd.weight"]["source_address"]
    query_address = roles["blk.0.attn_q.weight"]["source_address"]
    output_address = roles["output.weight"]["source_address"]

    assert token_address["shard_index"] == 0
    assert query_address["shard_index"] == 0
    assert output_address["shard_index"] == 1
    assert token_address["source_content_digest"] == shards.shards[0].source_content_digest
    assert output_address["source_content_digest"] == shards.shards[1].source_content_digest

    assert evidence["tie_policy_evidence"]["same_source_file"] is False
    assert evidence["tie_policy_evidence"]["gguf_storage_alias_to_token_embedding"] is False


def test_qwen3_shard_set_role_ground_preserves_shape_contradictions(tmp_path):
    shards = _shard_set(tmp_path, wrong_query_shape=True)
    role_ground = Qwen3ShardSetTensorRoleGround.build(shards, _hf())
    evidence = role_ground.to_dict()

    assert evidence["outcome"] == "CONTRADICTED"
    assert "query_projection" in evidence["contradictory_roles"]
    query = next(
        item for item in evidence["roles"]
        if item["gguf_tensor"] == "blk.0.attn_q.weight"
    )
    assert query["source_address"]["shard_index"] == 0


def test_tied_output_absence_remains_unobservable_in_a_shard_set(tmp_path):
    shards = _shard_set(tmp_path, omit_output=True)
    role_ground = Qwen3ShardSetTensorRoleGround.build(
        shards, _hf(tie_word_embeddings=True)
    )
    evidence = role_ground.to_dict()

    assert evidence["outcome"] == "ROLE_SHAPES_MATCHED"
    assert "language_model_head" in evidence["unobservable_roles"]
    assert evidence["tie_policy_evidence"]["gguf_output_tensor_present"] is False
    assert evidence["tie_policy_evidence"]["status"] == "unobservable"


def test_shard_set_role_ground_requires_typed_inputs(tmp_path):
    shards = _shard_set(tmp_path)
    with pytest.raises(TypeError, match="GGUFShardSetGround"):
        Qwen3ShardSetTensorRoleGround.build(shards.to_dict(), _hf())
