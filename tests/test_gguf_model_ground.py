"""GGUF-001: format, byte-span, and codec-layout Ground tests."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import pytest

from mailcpu.gguf_model_ground import (
    GGML_RETIRED_CODES,
    GGUFGroundRefused,
    GGUFRepresentationGround,
    GGML_TYPES,
)


def _u32(value, order="<"):
    return struct.pack(order + "I", value)


def _u64(value, order="<"):
    return struct.pack(order + "Q", value)


def _string(value: bytes, order="<"):
    return _u64(len(value), order) + value


def _meta(key: str, value_type: int, value: bytes, order="<"):
    return _string(key.encode("ascii"), order) + _u32(value_type, order) + value


def _string_value(value: bytes, order="<"):
    return _string(value, order)


def _u32_value(value: int, order="<"):
    return _u32(value, order)


def _array_value(element_type: int, values: list[bytes], order="<"):
    return _u32(element_type, order) + _u64(len(values), order) + b"".join(values)


def _tensor(name: str, dimensions: tuple[int, ...], type_id: int, offset: int, order="<"):
    return (
        _string(name.encode("utf-8"), order)
        + _u32(len(dimensions), order)
        + b"".join(_u64(dimension, order) for dimension in dimensions)
        + _u32(type_id, order)
        + _u64(offset, order)
    )


def _build_gguf(
    *,
    version: int = 3,
    order: str = "<",
    metadata: list[tuple[str, int, bytes]] | None = None,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    alignment: int = 32,
    data_bytes: int = 256,
):
    metadata = metadata if metadata is not None else [
        ("general.architecture", 8, _string_value(b"qwen3", order)),
        ("general.alignment", 4, _u32_value(alignment, order)),
        ("tokenizer.ggml.tokens", 9, _array_value(8, [_string_value(b"<unk>", order), _string_value(b"\xff", order)], order)),
        ("tokenizer.ggml.merges", 9, _array_value(8, [_string_value(b"a b", order)], order)),
    ]
    tensors = tensors if tensors is not None else [
        ("output_norm.weight", (4,), 0, 0),
        ("blk.0.attn_q.weight", (32, 2), 8, 32),
    ]
    payload = b"GGUF" + _u32(version, order) + _u64(len(tensors), order) + _u64(len(metadata), order)
    payload += b"".join(_meta(k, ty, value, order) for k, ty, value in metadata)
    payload += b"".join(_tensor(name, dims, type_id, offset, order) for name, dims, type_id, offset in tensors)
    data_offset = (len(payload) + alignment - 1) & ~(alignment - 1)
    payload += bytes(data_offset - len(payload))
    payload += bytes(data_bytes)
    return payload, data_offset


def _ground(path: Path, data: bytes, **kwargs):
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
        **kwargs,
    )


def test_little_endian_v3_binds_source_metadata_and_quantized_tensor_extents(tmp_path):
    data, data_start = _build_gguf()
    path = tmp_path / "model.gguf"
    ground = _ground(path, data)
    assert ground.gguf_version == 3
    assert ground.byte_order == "little"
    assert ground.architecture == "qwen3"
    assert ground.tensor_data_offset == data_start
    assert ground.selected_metadata["tokenizer.ggml.tokens"]["count"] == 2
    assert ground.selected_metadata["tokenizer.ggml.tokens"]["payload_verified"] is False
    tensors = {tensor.name: tensor for tensor in ground.tensors}
    assert tensors["output_norm.weight"].encoded_bytes == 16
    assert tensors["blk.0.attn_q.weight"].encoded_bytes == 68
    assert tensors["blk.0.attn_q.weight"].block_elements == 32
    assert tensors["blk.0.attn_q.weight"].block_bytes == 34
    assert tensors["blk.0.attn_q.weight"].file_offset == data_start + 32
    assert ground.tensor_layout_complete
    assert ground.is_single_file_model
    assert ground.to_dict()["weights_fully_verified"] is False
    assert ground.to_dict()["semantic_model_ground_admitted"] is False
    assert len(ground.descriptor_digest) == 64


def test_big_endian_v3_uses_big_endian_fields_and_tensor_directory(tmp_path):
    data, data_start = _build_gguf(order=">", tensors=[
        ("a", (32,), 8, 0),
    ], data_bytes=64)
    ground = _ground(tmp_path / "big.gguf", data)
    assert ground.byte_order == "big"
    assert ground.architecture == "qwen3"
    assert ground.tensors[0].encoded_bytes == 34
    assert ground.tensors[0].file_offset == data_start


def test_little_endian_v2_is_admitted_but_big_endian_v2_is_not(tmp_path):
    data, _ = _build_gguf(version=2)
    assert _ground(tmp_path / "v2.gguf", data).gguf_version == 2
    big, _ = _build_gguf(version=2, order=">")
    with pytest.raises(GGUFGroundRefused, match="requires version 3"):
        _ground(tmp_path / "bad-big-v2.gguf", big)


@pytest.mark.parametrize("type_id", sorted(GGML_TYPES))
def test_codec_registry_block_geometry_is_self_consistent(type_id, tmp_path):
    name, block_elements, block_bytes = GGML_TYPES[type_id]
    if block_elements is None:
        dims = (1,)
        tensor_size = 64
    else:
        dims = (block_elements * 2,)
        tensor_size = 2 * block_bytes
    # Place each tensor at a block-aligned file offset and leave enough bytes
    # for its independently declared encoded extent.
    data, _ = _build_gguf(
        tensors=[("test.weight", dims, type_id, 0)],
        data_bytes=max(128, tensor_size + 32),
    )
    ground = _ground(tmp_path / f"type-{type_id}.gguf", data)
    tensor = ground.tensors[0]
    assert tensor.type_id == type_id
    assert tensor.type_name == name
    if block_elements is None:
        assert tensor.encoded_bytes is None
        assert tensor.layout_status == "unknown-codec"
    else:
        assert tensor.encoded_bytes == tensor_size
        assert tensor.block_elements == block_elements
        assert tensor.block_bytes == block_bytes
        assert tensor.layout_status == "verified"


def test_retired_and_future_tensor_types_remain_opaque_and_unadmitted(tmp_path):
    for type_id in sorted(GGML_RETIRED_CODES | {44, 255, 0xFFFFFFFF}):
        data, _ = _build_gguf(
            tensors=[("opaque.tensor", (16,), type_id, 0)],
            data_bytes=64,
        )
        ground = _ground(tmp_path / f"opaque-{type_id}.gguf", data)
        tensor = ground.tensors[0]
        assert tensor.encoded_bytes is None
        assert not ground.tensor_layout_complete
        report = ground.admission_report(
            supported_architectures=("qwen3",),
            supported_tensor_types=("F32", "Q8_0"),
        )
        assert not report["admitted"]
        assert report["unknown_tensor_types"]


def test_backend_admission_requires_explicit_architecture_codec_and_single_file_claim(tmp_path):
    data, _ = _build_gguf()
    ground = _ground(tmp_path / "model.gguf", data)
    assert ground.admission_report(
        supported_architectures=("qwen3",),
        supported_tensor_types=("F32", "Q8_0"),
    )["admitted"]
    assert not ground.admission_report(
        supported_architectures=("qwen35",),
        supported_tensor_types=("F32", "Q8_0"),
    )["admitted"]
    assert not ground.admission_report(
        supported_architectures=("qwen3",),
        supported_tensor_types=("F32",),
    )["admitted"]


def test_split_model_is_described_but_not_admitted_as_complete(tmp_path):
    metadata = [
        ("general.architecture", 8, _string_value(b"qwen3")),
        ("split.no", 2, struct.pack("<H", 0)),
        ("split.count", 2, struct.pack("<H", 2)),
    ]
    data, _ = _build_gguf(metadata=metadata, tensors=[("shard.tensor", (4,), 0, 0)], data_bytes=64)
    ground = _ground(tmp_path / "shard.gguf", data)
    assert ground.shard_index == 0
    assert ground.shard_count == 2
    assert not ground.is_single_file_model
    report = ground.admission_report(
        supported_architectures=("qwen3",),
        supported_tensor_types=("F32",),
    )
    assert not report["admitted"]
    assert any("split across" in reason for reason in report["reasons"])


def test_nested_metadata_arrays_are_skipped_without_decoding_token_bytes(tmp_path):
    nested = _array_value(9, [
        _array_value(8, [_string_value(b"\xff"), _string_value(b"\xfe")]),
        _array_value(8, [_string_value(b"ok")]),
    ])
    metadata = [
        ("general.architecture", 8, _string_value(b"qwen3")),
        ("tokenizer.ggml.tokens", 9, _array_value(8, [_string_value(b"\xff")])),
        ("vendor.nested", 9, nested),
    ]
    data, _ = _build_gguf(metadata=metadata, tensors=[("w", (4,), 0, 0)], data_bytes=64)
    ground = _ground(tmp_path / "nested.gguf", data)
    assert ground.selected_metadata["tokenizer.ggml.tokens"]["count"] == 1
    assert any(entry.key == "vendor.nested" and entry.array_element_type == 9 for entry in ground.metadata_inventory)


def test_unknown_metadata_key_is_preserved_in_inventory_and_duplicate_keys_refuse(tmp_path):
    metadata = [
        ("general.architecture", 8, _string_value(b"qwen3")),
        ("vendor.new_field", 8, _string_value(b"future")),
    ]
    data, _ = _build_gguf(metadata=metadata, tensors=[("w", (4,), 0, 0)], data_bytes=64)
    ground = _ground(tmp_path / "unknown-meta.gguf", data)
    assert any(entry.key == "vendor.new_field" for entry in ground.metadata_inventory)

    duplicate = metadata + [("general.architecture", 8, _string_value(b"qwen3"))]
    data, _ = _build_gguf(metadata=duplicate, tensors=[("w", (4,), 0, 0)], data_bytes=64)
    with pytest.raises(GGUFGroundRefused, match="duplicated"):
        _ground(tmp_path / "duplicate.gguf", data)


def test_bad_alignment_block_shape_and_tensor_extents_refuse(tmp_path):
    data, _ = _build_gguf(
        metadata=[
            ("general.architecture", 8, _string_value(b"qwen3")),
            ("general.alignment", 4, _u32_value(3)),
        ],
        tensors=[("w", (4,), 0, 0)],
        alignment=32,
        data_bytes=64,
    )
    with pytest.raises(GGUFGroundRefused, match="alignment"):
        _ground(tmp_path / "bad-align.gguf", data)

    data, _ = _build_gguf(tensors=[("q", (31,), 8, 0)], data_bytes=128)
    with pytest.raises(GGUFGroundRefused, match="divisible"):
        _ground(tmp_path / "bad-block.gguf", data)

    data, _ = _build_gguf(tensors=[("w", (4,), 0, 224)], data_bytes=128)
    with pytest.raises(GGUFGroundRefused, match="extends beyond"):
        _ground(tmp_path / "bad-extent.gguf", data)

    data, _ = _build_gguf(tensors=[("w", (4,), 0, 1)], data_bytes=128)
    with pytest.raises(GGUFGroundRefused, match="GGUF-aligned"):
        _ground(tmp_path / "bad-offset.gguf", data)


def test_overlapping_tensor_spans_refuse_but_exact_aliases_are_described(tmp_path):
    overlap, _ = _build_gguf(tensors=[
        ("a", (16,), 0, 0),
        ("b", (16,), 0, 32),
    ], data_bytes=128)
    with pytest.raises(GGUFGroundRefused, match="overlaps"):
        _ground(tmp_path / "overlap.gguf", overlap)

    alias, _ = _build_gguf(tensors=[
        ("a", (16,), 0, 0),
        ("b", (16,), 0, 0),
    ], data_bytes=64)
    ground = _ground(tmp_path / "alias.gguf", alias)
    assert ground.tensors[1].layout_status == "exact-alias"
    assert ground.tensors[1].alias_of == "a"


def test_header_limits_truncation_and_invalid_magic_refuse(tmp_path):
    valid, _ = _build_gguf()
    cases = [
        b"",
        b"NOPE" + valid[4:],
        valid[:20],
        valid[:40],
        valid[:4] + _u32(99) + valid[8:],
    ]
    for index, data in enumerate(cases):
        path = tmp_path / f"bad-{index}.gguf"
        with pytest.raises(GGUFGroundRefused):
            _ground(path, data)
    path = tmp_path / "too-large-header.gguf"
    path.write_bytes(valid)
    with pytest.raises(GGUFGroundRefused, match="header"):
        GGUFRepresentationGround.from_file(
            path,
            expected_content_digest=hashlib.sha256(valid).hexdigest(),
            expected_size_bytes=len(valid),
            max_header_bytes=24,
        )


def test_source_digest_size_and_stat_signature_must_match(tmp_path):
    data, _ = _build_gguf()
    path = tmp_path / "model.gguf"
    path.write_bytes(data)
    signature = (
        path.stat().st_dev, path.stat().st_ino, path.stat().st_size,
        path.stat().st_mtime_ns, path.stat().st_ctime_ns,
    )
    with pytest.raises(GGUFGroundRefused, match="content digest"):
        GGUFRepresentationGround.from_file(
            path, expected_content_digest="0" * 64, expected_size_bytes=len(data)
        )
    with pytest.raises(GGUFGroundRefused, match="size"):
        GGUFRepresentationGround.from_file(
            path, expected_content_digest=hashlib.sha256(data).hexdigest(),
            expected_size_bytes=len(data) + 1,
        )
    path.write_bytes(data + b"x")
    with pytest.raises(GGUFGroundRefused, match="changed after"):
        GGUFRepresentationGround.from_file(
            path, expected_content_digest=hashlib.sha256(data).hexdigest(),
            expected_size_bytes=len(data) + 1, expected_stat_signature=signature,
        )


def test_tensor_address_is_bound_to_source_but_not_claimed_as_parameter_semantics(tmp_path):
    data, data_start = _build_gguf()
    ground = _ground(tmp_path / "model.gguf", data)
    address = ground.tensor_address("blk.0.attn_q.weight")
    assert address["source_content_digest"] == hashlib.sha256(data).hexdigest()
    assert address["tensor"]["file_offset"] == data_start + 32
    assert address["parameter_semantics_verified"] is False
    with pytest.raises(GGUFGroundRefused, match="not present"):
        ground.tensor_address("missing")
