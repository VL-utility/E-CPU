"""Conformance tests for complete GGUF shard-set composition."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import pytest

from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.gguf_shard_set import GGUFShardSetGround, GGUFGroundRefused


def _u16(value: int) -> bytes:
    return struct.pack("<H", value)


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _string(value: bytes) -> bytes:
    return _u64(len(value)) + value


def _metadata(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _tensor(name: str, type_id: int, offset: int) -> bytes:
    return (
        _string(name.encode("utf-8"))
        + _u32(1)
        + _u64(4)
        + _u32(type_id)
        + _u64(offset)
    )


def _make_gguf(
    *,
    index: int,
    count: int,
    tensor_names: tuple[str, ...],
    architecture: str = "qwen3",
    block_count: int = 4,
    alignment: int = 32,
    tensor_type: int = 0,
    tokenizer_values: tuple[bytes, ...] | None = None,
    header_note: bytes = b"",
    include_split_no: bool = True,
    include_split_count: bool = True,
) -> bytes:
    metadata = [
        _metadata("general.architecture", 8, _string(architecture.encode("ascii"))),
        _metadata("general.alignment", 4, _u32(alignment)),
        _metadata("qwen3.block_count", 4, _u32(block_count)),
    ]
    if include_split_no:
        metadata.append(_metadata("split.no", 2, _u16(index)))
    if include_split_count:
        metadata.append(_metadata("split.count", 2, _u16(count)))
    if header_note:
        metadata.append(_metadata("vendor.shard_note", 8, _string(header_note)))
    if tokenizer_values is not None:
        tokenizer_payload = (
            _u32(8)
            + _u64(len(tokenizer_values))
            + b"".join(_string(value) for value in tokenizer_values)
        )
        metadata.append(_metadata("tokenizer.ggml.tokens", 9, tokenizer_payload))
    tensors = [
        _tensor(name, tensor_type, position * 32)
        for position, name in enumerate(tensor_names)
    ]
    header = (
        b"GGUF"
        + _u32(3)
        + _u64(len(tensors))
        + _u64(len(metadata))
        + b"".join(metadata)
        + b"".join(tensors)
    )
    data_offset = (len(header) + alignment - 1) & ~(alignment - 1)
    return header + bytes(data_offset - len(header)) + bytes(256)


def _ground(
    root: Path,
    *,
    index: int,
    count: int = 2,
    tensor_names: tuple[str, ...] | None = None,
    architecture: str = "qwen3",
    block_count: int = 4,
    alignment: int = 32,
    tensor_type: int = 0,
    tokenizer_values: tuple[bytes, ...] | None = None,
    header_note: bytes = b"",
    include_split_no: bool = True,
    include_split_count: bool = True,
) -> GGUFRepresentationGround:
    names = tensor_names or (f"shard{index}.weight",)
    data = _make_gguf(
        index=index,
        count=count,
        tensor_names=names,
        architecture=architecture,
        block_count=block_count,
        alignment=alignment,
        tensor_type=tensor_type,
        tokenizer_values=tokenizer_values,
        header_note=header_note,
        include_split_no=include_split_no,
        include_split_count=include_split_count,
    )
    path = f"shard-{index}-{count}-{architecture}-{block_count}-{alignment}-{tensor_type}.gguf"
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )


def test_complete_shard_set_is_order_independent_and_binds_every_source(tmp_path):
    shard0 = _ground(
        tmp_path, index=0, tensor_names=("token_embd.weight", "blk.0.attn_q.weight")
    )
    shard1 = _ground(
        tmp_path, index=1, tensor_names=("output.weight", "blk.1.attn_q.weight")
    )

    forward = GGUFShardSetGround.from_grounds((shard0, shard1))
    reverse = GGUFShardSetGround.from_grounds((shard1, shard0))

    assert tuple(shard.shard_index for shard in forward.shards) == (0, 1)
    assert forward.shard_count == 2
    assert forward.tensor_count == 4
    assert forward.tensor_names == (
        "blk.0.attn_q.weight",
        "blk.1.attn_q.weight",
        "output.weight",
        "token_embd.weight",
    )
    assert forward.descriptor_digest == reverse.descriptor_digest

    address = forward.tensor_address("token_embd.weight")
    assert address["shard_index"] == 0
    assert address["shard_count"] == 2
    assert address["source_content_digest"] == shard0.source_content_digest
    assert address["parameter_semantics_verified"] is False

    report = forward.admission_report(
        supported_architectures=("qwen3",),
        supported_tensor_types=("F32",),
    )
    assert report["admitted"] is True
    assert report["admission_scope"].endswith("codec-coverage-only")
    assert report["semantic_model_ground_admitted"] is False
    assert report["weights_fully_verified"] is False
    assert report["numeric_qualification"] == "not-performed"


def test_missing_shard_is_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0)
    with pytest.raises(GGUFGroundRefused, match="incomplete"):
        GGUFShardSetGround.from_grounds((shard0,))



def test_every_shard_must_explicitly_declare_split_index_and_count(tmp_path):
    shard0 = _ground(tmp_path, index=0, include_split_no=False)
    shard1 = _ground(tmp_path, index=1)

    with pytest.raises(GGUFGroundRefused, match="explicitly declare split.no and split.count"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_duplicate_shard_index_is_rejected(tmp_path):
    shard0a = _ground(tmp_path, index=0, tensor_names=("a.weight",))
    shard0b = _ground(tmp_path, index=0, tensor_names=("b.weight",))
    with pytest.raises(GGUFGroundRefused, match="incomplete"):
        GGUFShardSetGround.from_grounds((shard0a, shard0b))


def test_inconsistent_declared_split_counts_are_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0, count=2)
    shard1 = _ground(tmp_path, index=1, count=3)
    with pytest.raises(GGUFGroundRefused, match="inconsistent split counts"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_duplicate_tensor_name_across_files_is_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0, tensor_names=("shared.weight",))
    shard1 = _ground(tmp_path, index=1, tensor_names=("shared.weight",))
    with pytest.raises(GGUFGroundRefused, match="occurs in shards"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_incompatible_architecture_is_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0, architecture="qwen3")
    shard1 = _ground(tmp_path, index=1, architecture="qwen3moe")
    with pytest.raises(GGUFGroundRefused, match="architecture"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_incompatible_shared_model_metadata_is_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0, block_count=4)
    shard1 = _ground(tmp_path, index=1, block_count=8)
    with pytest.raises(GGUFGroundRefused, match="shared metadata key"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_format_alignment_mismatch_is_rejected(tmp_path):
    shard0 = _ground(tmp_path, index=0, alignment=32)
    shard1 = _ground(tmp_path, index=1, alignment=64)
    with pytest.raises(GGUFGroundRefused, match="alignment"):
        GGUFShardSetGround.from_grounds((shard0, shard1))


def test_unknown_codec_can_be_composed_but_is_not_admitted(tmp_path):
    shard0 = _ground(tmp_path, index=0, tensor_type=0)
    shard1 = _ground(tmp_path, index=1, tensor_type=255)
    composed = GGUFShardSetGround.from_grounds((shard0, shard1))

    assert composed.tensor_layout_complete is False
    report = composed.admission_report(
        supported_architectures=("qwen3",),
        supported_tensor_types=("F32",),
    )
    assert report["admitted"] is False
    assert report["unknown_tensor_types"]
    assert "byte-layout descriptor" in report["reasons"][0]


def test_descriptor_digest_changes_when_one_shard_source_changes(tmp_path):
    shard0a = _ground(tmp_path, index=0, tensor_names=("original.weight",))
    shard0b = _ground(tmp_path, index=0, tensor_names=("revised.weight",))
    shard1 = _ground(tmp_path, index=1)

    first = GGUFShardSetGround.from_grounds((shard0a, shard1))
    second = GGUFShardSetGround.from_grounds((shard0b, shard1))
    assert first.descriptor_digest != second.descriptor_digest



def test_shared_array_metadata_compares_structure_not_file_offsets_or_payload_bytes(tmp_path):
    shard0 = _ground(
        tmp_path,
        index=0,
        tokenizer_values=(b"a", b"b"),
        header_note=b"short",
    )
    shard1 = _ground(
        tmp_path,
        index=1,
        tokenizer_values=(b"one-is-longer", b"two"),
        header_note=b"a much longer shard-local header note",
    )

    composed = GGUFShardSetGround.from_grounds((shard0, shard1))
    tokens = composed.shared_selected_metadata["tokenizer.ggml.tokens"]

    assert tokens["element_type"] == 8
    assert tokens["count"] == 2
    assert tokens["payload_verified"] is False
    assert tokens["payload_bytes_compared"] is False
    assert shard0.selected_metadata["tokenizer.ggml.tokens"]["value_offset"] != (
        shard1.selected_metadata["tokenizer.ggml.tokens"]["value_offset"]
    )
    assert composed.descriptor_digest


def test_shared_array_metadata_count_mismatch_is_rejected(tmp_path):
    shard0 = _ground(
        tmp_path, index=0, tokenizer_values=(b"a", b"b")
    )
    shard1 = _ground(
        tmp_path, index=1, tokenizer_values=(b"a", b"b", b"c")
    )

    with pytest.raises(GGUFGroundRefused, match="shared metadata key"):
        GGUFShardSetGround.from_grounds((shard0, shard1))
