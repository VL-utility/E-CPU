"""Reference tests for the intentionally narrow Q4_0/Q8_0 dequantization lens."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct

import pytest

from mailcpu.computational_objects import ComputationalObjectStore
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.ggml_dequantization_lens import (
    GGMLDequantizationRefused,
    dequantize_ggml_block,
    dequantize_snapshot_block,
)
from mailcpu.packed_gguf_weight_ground import PackedGGUFWeightSnapshot


class MemoryPages:
    page_size = 256

    def __init__(self):
        self.pages = {}

    def put_page(self, page):
        digest = hashlib.sha256(page).hexdigest()
        self.pages[digest] = page
        return digest

    def get_page(self, digest):
        return self.pages[digest]


def _u32(value, order="<"):
    return struct.pack(order + "I", value)


def _u64(value, order="<"):
    return struct.pack(order + "Q", value)


def _string(raw: bytes, order="<"):
    return _u64(len(raw), order) + raw


def _gguf(raw_block: bytes, type_id: int, *, order="<", version=3):
    metadata = [
        _string(b"general.architecture", order) + _u32(8, order) + _string(b"qwen3", order),
        _string(b"general.alignment", order) + _u32(4, order) + _u32(32, order),
    ]
    tensor = (
        _string(b"blk.0.test.weight", order)
        + _u32(1, order)
        + _u64(32, order)
        + _u32(type_id, order)
        + _u64(0, order)
    )
    header = b"GGUF" + _u32(version, order) + _u64(1, order) + _u64(len(metadata), order)
    header += b"".join(metadata) + tensor
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + raw_block + bytes(64 - len(raw_block))


def _ground(tmp_path: Path, data: bytes):
    path = tmp_path / "one-block.gguf"
    path.write_bytes(data)
    ground = GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
    )
    store = ComputationalObjectStore(MemoryPages(), chunk_size=256)
    snapshot = PackedGGUFWeightSnapshot.ingest(ground, path, store)
    return ground, snapshot, store


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def test_q4_0_low_and_high_nibbles_decode_in_ggml_element_order():
    raw = struct.pack("<e", 0.5) + bytes([0x10] * 16)
    values = dequantize_ggml_block(2, raw)
    assert len(values) == 32
    assert values[:16] == tuple([-4.0] * 16)
    assert values[16:] == tuple([-3.5] * 16)


def test_q4_0_zero_scale_and_signed_code_offset():
    raw = struct.pack("<e", -0.25) + bytes([0x8F] * 16)
    values = dequantize_ggml_block(2, raw)
    assert values[:16] == tuple([-1.75] * 16)
    assert values[16:] == tuple([0.0] * 16)


def test_q4_1_unsigned_nibbles_apply_scale_and_minimum():
    raw = struct.pack("<ee", 0.5, -1.0) + bytes([0x10] * 16)
    values = dequantize_ggml_block(3, raw)
    assert values[:16] == tuple([-1.0] * 16)
    assert values[16:] == tuple([-0.5] * 16)


def test_q5_0_high_bit_plane_is_applied_to_both_nibble_halves():
    raw = struct.pack("<eI", 0.5, 0xFFFFFFFF) + bytes([0x10] * 16)
    values = dequantize_ggml_block(6, raw)
    assert values[:16] == tuple([0.5] * 16)
    assert values[16:] == tuple([0.0] * 16)


def test_q5_1_high_bit_plane_scale_and_minimum_are_applied():
    raw = struct.pack("<eeI", 0.5, -2.0, 0xFFFFFFFF) + bytes([0x10] * 16)
    values = dequantize_ggml_block(7, raw)
    assert values[:16] == tuple([6.5] * 16)
    assert values[16:] == tuple([6.0] * 16)


def test_q8_0_signed_integer_codes_decode_to_binary32():
    quant = [-128, -127, -1, 0, 1, 127] * 5 + [-64, 64]
    assert len(quant) == 32
    raw = struct.pack("<e32b", 0.25, *quant)
    values = dequantize_ggml_block(8, raw)
    assert values == tuple(_f32(0.25 * q) for q in quant)


def test_q4_0_and_q8_0_codec_lens_reject_unknown_type_or_wrong_extent():
    with pytest.raises(GGMLDequantizationRefused, match="not admitted"):
        dequantize_ggml_block(12, bytes(144))
    with pytest.raises(GGMLDequantizationRefused, match="exactly 18 bytes"):
        dequantize_ggml_block(2, bytes(17))
    with pytest.raises(GGMLDequantizationRefused, match="exactly 20 bytes"):
        dequantize_ggml_block(3, bytes(19))
    with pytest.raises(GGMLDequantizationRefused, match="exactly 22 bytes"):
        dequantize_ggml_block(6, bytes(21))
    with pytest.raises(GGMLDequantizationRefused, match="exactly 24 bytes"):
        dequantize_ggml_block(7, bytes(23))
    with pytest.raises(GGMLDequantizationRefused, match="exactly 34 bytes"):
        dequantize_ggml_block(8, bytes(33))


def test_nonfinite_half_scale_is_refused():
    q4 = struct.pack("<H", 0x7C00) + bytes(16)
    q8 = struct.pack("<H", 0xFC00) + bytes(32)
    with pytest.raises(GGMLDequantizationRefused, match="finite"):
        dequantize_ggml_block(2, q4)
    with pytest.raises(GGMLDequantizationRefused, match="finite"):
        dequantize_ggml_block(8, q8)


@pytest.mark.parametrize(
    "type_id,raw,expected",
    [
        (2, struct.pack("<e", 0.5) + bytes([0x10] * 16), [-4.0] * 16 + [-3.5] * 16),
        (3, struct.pack("<ee", 0.5, -1.0) + bytes([0x10] * 16), [-1.0] * 16 + [-0.5] * 16),
        (6, struct.pack("<eI", 0.5, 0xFFFFFFFF) + bytes([0x10] * 16), [0.5] * 16 + [0.0] * 16),
        (7, struct.pack("<eeI", 0.5, -2.0, 0xFFFFFFFF) + bytes([0x10] * 16), [6.5] * 16 + [6.0] * 16),
        (8, struct.pack("<e32b", 0.25, *([2] * 32)), [0.5] * 32),
    ],
)
def test_snapshot_dequantization_binds_source_object_and_codec(type_id, raw, expected, tmp_path):
    data = _gguf(raw, type_id)
    ground, snapshot, store = _ground(tmp_path, data)
    decoded = dequantize_snapshot_block(
        ground,
        snapshot,
        store,
        tensor="blk.0.test.weight",
        row=0,
        block_in_row=0,
    )
    assert decoded.values_f32 == tuple(expected)
    assert decoded.representation_digest == ground.descriptor_digest
    assert decoded.source_content_digest == ground.source_content_digest
    assert decoded.snapshot_identity == snapshot.identity
    assert decoded.type_id == type_id
    assert decoded.raw_sha256 == hashlib.sha256(raw).hexdigest()
    assert decoded.to_dict()["claims"]["numerical_model_equivalence_verified"] is False


def test_snapshot_dequantization_refuses_mismatched_snapshot_and_big_endian(tmp_path):
    raw = struct.pack("<e", 0.5) + bytes([0x10] * 16)
    little = _gguf(raw, 2)
    ground, snapshot, store = _ground(tmp_path, little)
    changed_path = tmp_path / "other.gguf"
    changed_data = _gguf(raw + bytes(16), 2)
    changed_path.write_bytes(changed_data)
    other_ground = GGUFRepresentationGround.from_file(
        changed_path,
        expected_content_digest=hashlib.sha256(changed_data).hexdigest(),
        expected_size_bytes=len(changed_data),
    )
    with pytest.raises(GGMLDequantizationRefused, match="different GGUF representation"):
        dequantize_snapshot_block(
            other_ground, snapshot, store,
            tensor="blk.0.test.weight", row=0, block_in_row=0,
        )

    big = _gguf(raw, 2, order=">", version=3)
    big_path = tmp_path / "big.gguf"
    big_path.write_bytes(big)
    big_ground = GGUFRepresentationGround.from_file(
        big_path,
        expected_content_digest=hashlib.sha256(big).hexdigest(),
        expected_size_bytes=len(big),
    )
    big_snapshot = PackedGGUFWeightSnapshot.ingest(
        big_ground, big_path, ComputationalObjectStore(MemoryPages(), chunk_size=256)
    )
    with pytest.raises(GGMLDequantizationRefused, match="big-endian"):
        dequantize_snapshot_block(
            big_ground, big_snapshot, store,
            tensor="blk.0.test.weight", row=0, block_in_row=0,
        )
