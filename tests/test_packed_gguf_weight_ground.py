"""Packed GGUF weights remain exact byte objects, not guessed scalar tensors."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import struct

import pytest

from mailcpu.gguf_model_ground import (
    GGUFGroundRefused,
    GGUFRepresentationGround,
)
from mailcpu.computational_objects import ComputationalObjectStore
from mailcpu.packed_gguf_weight_ground import (
    PackedGGUFParameterSpace,
    PackedGGUFWeightSnapshot,
    PackedWeightGroundRefused,
)


@dataclass(frozen=True)
class ObjectManifest:
    size_bytes: int
    content_digest: str
    manifest_digest: str

    def to_dict(self):
        return {
            "size_bytes": self.size_bytes,
            "content_digest": self.content_digest,
            "manifest_digest": self.manifest_digest,
        }


class MemoryPages:
    """Small page backing for the real E-CPU ComputationalObjectStore."""

    page_size = 256

    def __init__(self):
        self.pages = {}

    def put_page(self, page):
        digest = hashlib.sha256(page).hexdigest()
        self.pages[digest] = page
        return digest

    def get_page(self, digest):
        return self.pages[digest]


class MemoryObjectStore:
    def __init__(self):
        self.store = ComputationalObjectStore(MemoryPages(), chunk_size=256)

    def put_stream(self, stream, size_bytes):
        return self.store.put_stream(stream, size_bytes)

    def read_range(self, manifest, offset, length):
        return self.store.read_range(manifest, offset, length)

    def verify(self, manifest):
        return self.store.verify(manifest)


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _string(value: bytes):
    return _u64(len(value)) + value


def _metadata(key: str, value_type: int, value: bytes):
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _tensor(name: str, shape: tuple[int, ...], type_id: int, offset: int):
    return (
        _string(name.encode("utf-8"))
        + _u32(len(shape))
        + b"".join(_u64(dimension) for dimension in shape)
        + _u32(type_id)
        + _u64(offset)
    )


def _gguf(*, unknown_type: int | None = None, split_count: int = 1):
    metadata = [
        _metadata("general.architecture", 8, _string(b"qwen3")),
        _metadata("general.alignment", 4, _u32(32)),
    ]
    tensors = [
        ("model.norm.weight", (4,), 0, 0),
        ("blk.0.attn_q.weight", (32, 2), 8, 32),
        ("blk.0.mlp.weight", (64,), 2, 128),
    ]
    if unknown_type is not None:
        tensors.append(("future.tensor", (16,), unknown_type, 192))
    if split_count != 1:
        metadata.extend([
            _metadata("split.no", 2, struct.pack("<H", 0)),
            _metadata("split.count", 2, struct.pack("<H", split_count)),
        ])

    header = b"GGUF" + _u32(3) + _u64(len(tensors)) + _u64(len(metadata))
    header += b"".join(metadata)
    header += b"".join(_tensor(*item) for item in tensors)
    data_offset = (len(header) + 31) & ~31
    blob = bytearray(256)
    for index in range(len(blob)):
        blob[index] = (index * 17 + 9) & 0xFF
    return header + bytes(data_offset - len(header)) + bytes(blob)


def _representation(path: Path, data: bytes, **kwargs):
    path.write_bytes(data)
    return GGUFRepresentationGround.from_file(
        path,
        expected_content_digest=hashlib.sha256(data).hexdigest(),
        expected_size_bytes=len(data),
        **kwargs,
    )


def test_representation_ground_rejects_forged_tensor_extent_and_registry_layout(tmp_path):
    data = _gguf()
    ground = _representation(tmp_path / "model.gguf", data)
    tensor = ground.tensors[0]

    with pytest.raises(GGUFGroundRefused, match="file address differs"):
        replace(
            ground,
            tensors=(replace(tensor, file_offset=tensor.file_offset + 1), *ground.tensors[1:]),
        )

    with pytest.raises(GGUFGroundRefused, match="encoded byte extent"):
        replace(tensor, encoded_bytes=tensor.encoded_bytes + 1)

    with pytest.raises(GGUFGroundRefused, match="pinned GGML registry"):
        replace(tensor, type_name="invented-q4", block_bytes=18)


def test_packed_snapshot_refuses_non_ecpu_manifest_descriptors(tmp_path):
    data = _gguf()
    ground = _representation(tmp_path / "model.gguf", data)
    space = PackedGGUFParameterSpace.from_representation(ground)
    forged = tuple(
        (tensor.name, ObjectManifest(
            size_bytes=tensor.encoded_bytes,
            content_digest="0" * 64,
            manifest_digest="1" * 64,
        ))
        for tensor in space.tensors
    )
    with pytest.raises(PackedWeightGroundRefused, match="typed E-CPU ComputationalObjectManifest"):
        PackedGGUFWeightSnapshot(space, forged)


def test_ingest_detects_source_mutation_during_object_publication(tmp_path):
    data = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, data)
    base = MemoryObjectStore()

    class MutatingStore:
        mutated = False

        def put_stream(self, stream, size_bytes):
            manifest = base.put_stream(stream, size_bytes)
            if not self.mutated:
                self.mutated = True
                changed = bytearray(path.read_bytes())
                changed[-1] ^= 1
                path.write_bytes(changed)
            return manifest

    with pytest.raises(PackedWeightGroundRefused, match="changed while packed tensor objects"):
        PackedGGUFWeightSnapshot.ingest(ground, path, MutatingStore())


def test_packed_parameter_space_uses_verified_gguf_block_geometry(tmp_path):
    data = _gguf()
    ground = _representation(tmp_path / "model.gguf", data)
    space = PackedGGUFParameterSpace.from_representation(ground)
    assert space.source_content_digest == hashlib.sha256(data).hexdigest()
    assert space.representation_digest == ground.descriptor_digest
    assert space.tensor("model.norm.weight").encoded_bytes == 16
    q8 = space.tensor("blk.0.attn_q.weight")
    assert q8.block_elements == 32
    assert q8.block_bytes == 34
    assert q8.row_count == 2
    assert q8.blocks_per_row == 1
    assert q8.encoded_bytes == 68
    assert q8.total_blocks == 2
    q4 = space.tensor("blk.0.mlp.weight")
    assert q4.type_name == "Q4_0"
    assert q4.encoded_bytes == 36
    assert space.to_dict()["no_dequantization"] is True
    assert len(space.digest) == 64


def test_packed_parameter_space_rejects_forged_alias_and_boolean_dimensions(tmp_path):
    data = _gguf()
    ground = _representation(tmp_path / "model.gguf", data)
    space = PackedGGUFParameterSpace.from_representation(ground)
    tensor = space.tensor("blk.0.attn_q.weight")

    with pytest.raises(PackedWeightGroundRefused, match="dimensions"):
        replace(tensor, dimensions_ggml_order=(True, 2))

    forged_alias = replace(tensor, name="alias.weight", alias_of="missing.weight")
    with pytest.raises(PackedWeightGroundRefused, match="alias target"):
        replace(space, tensors=tuple(sorted((*space.tensors, forged_alias), key=lambda item: item.name)))


def test_ingest_streams_exact_packed_tensor_payloads_into_ecpu_objects(tmp_path):
    data = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, data)
    store = MemoryObjectStore()
    snapshot = PackedGGUFWeightSnapshot.ingest(ground, path, store)
    assert snapshot.space.representation_digest == ground.descriptor_digest
    assert snapshot.verify_all(store)
    assert len(snapshot.identity) == 64

    data_start = ground.tensor_data_offset
    for tensor in snapshot.space.tensors:
        raw = snapshot.tensor_raw(store, tensor.name, max_bytes=tensor.encoded_bytes)
        expected = data[
            tensor.tensor_file_offset:tensor.tensor_file_offset + tensor.encoded_bytes
        ]
        assert raw == expected
        assert snapshot.manifest_for(tensor.name).content_digest == hashlib.sha256(expected).hexdigest()


def test_observe_block_returns_exact_raw_q8_and_q4_codes_without_dequantization(tmp_path):
    data = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, data)
    store = MemoryObjectStore()
    snapshot = PackedGGUFWeightSnapshot.ingest(ground, path, store)

    q8 = snapshot.observe_block(
        store,
        "blk.0.attn_q.weight",
        row=1,
        block_in_row=0,
    )
    q8_tensor = snapshot.space.tensor("blk.0.attn_q.weight")
    expected_q8 = data[
        q8_tensor.tensor_file_offset + q8_tensor.row_bytes:
        q8_tensor.tensor_file_offset + q8_tensor.row_bytes + q8_tensor.block_bytes
    ]
    assert bytes.fromhex(q8["raw_hex"]) == expected_q8
    assert q8["raw_sha256"] == hashlib.sha256(expected_q8).hexdigest()
    assert q8["tensor_byte_offset"] == q8_tensor.row_bytes
    assert q8["dequantization_performed"] is False
    assert q8["value_semantics"] == "raw-packed-code-and-scale-bits"

    q4 = snapshot.observe_block(
        store,
        "blk.0.mlp.weight",
        row=0,
        block_in_row=1,
    )
    q4_tensor = snapshot.space.tensor("blk.0.mlp.weight")
    expected_q4 = data[
        q4_tensor.tensor_file_offset + q4_tensor.block_bytes:
        q4_tensor.tensor_file_offset + 2 * q4_tensor.block_bytes
    ]
    assert bytes.fromhex(q4["raw_hex"]) == expected_q4
    assert q4["type_name"] == "Q4_0"


def test_packed_block_coordinates_and_materialization_budgets_are_bounded(tmp_path):
    data = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, data)
    store = MemoryObjectStore()
    snapshot = PackedGGUFWeightSnapshot.ingest(ground, path, store)

    with pytest.raises(PackedWeightGroundRefused, match="row coordinate"):
        snapshot.observe_block(store, "blk.0.attn_q.weight", row=2, block_in_row=0)
    with pytest.raises(PackedWeightGroundRefused, match="block coordinate"):
        snapshot.observe_block(store, "blk.0.attn_q.weight", row=0, block_in_row=1)
    with pytest.raises(PackedWeightGroundRefused, match="materialization budget"):
        snapshot.tensor_raw(store, "blk.0.attn_q.weight", max_bytes=16)
    with pytest.raises(PackedWeightGroundRefused, match="absent"):
        snapshot.observe_block(store, "missing", row=0, block_in_row=0)


def test_unknown_retired_and_split_gguf_cannot_become_packed_weight_spaces(tmp_path):
    unknown = _gguf(unknown_type=44)
    ground = _representation(tmp_path / "unknown.gguf", unknown)
    with pytest.raises(PackedWeightGroundRefused, match="unknown/retired"):
        PackedGGUFParameterSpace.from_representation(ground)

    split = _gguf(split_count=2)
    ground = _representation(tmp_path / "split.gguf", split)
    with pytest.raises(PackedWeightGroundRefused, match="split GGUF"):
        PackedGGUFParameterSpace.from_representation(ground)


def test_ingest_refuses_source_bytes_different_from_the_representation_ground(tmp_path):
    original = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, original)
    path.write_bytes(original + b"changed")
    with pytest.raises(PackedWeightGroundRefused, match="regular file size"):
        PackedGGUFWeightSnapshot.ingest(ground, path, MemoryObjectStore())


def test_ingest_refuses_source_content_digest_mismatch_with_same_size(tmp_path):
    original = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, original)
    modified = bytearray(original)
    modified[-1] ^= 1
    path.write_bytes(modified)
    with pytest.raises(PackedWeightGroundRefused, match="differ from the admitted representation"):
        PackedGGUFWeightSnapshot.ingest(ground, path, MemoryObjectStore())


def test_representation_and_snapshot_identities_are_source_and_value_bound(tmp_path):
    data = _gguf()
    path = tmp_path / "model.gguf"
    ground = _representation(path, data)
    store_a = MemoryObjectStore()
    store_b = MemoryObjectStore()
    a = PackedGGUFWeightSnapshot.ingest(ground, path, store_a)
    b = PackedGGUFWeightSnapshot.ingest(ground, path, store_b)
    assert a.identity == b.identity
    assert a.space.digest == b.space.digest

    other = bytearray(data)
    other[-1] ^= 1
    other_path = tmp_path / "other.gguf"
    other_ground = _representation(other_path, bytes(other))
    other_snapshot = PackedGGUFWeightSnapshot.ingest(other_ground, other_path, MemoryObjectStore())
    assert other_snapshot.identity != a.identity


def test_alias_tensors_bind_identical_content_objects(tmp_path):
    # A pair of exact aliases is a valid source representation relation.
    metadata = [
        _metadata("general.architecture", 8, _string(b"qwen3")),
        _metadata("general.alignment", 4, _u32(32)),
    ]
    tensor_records = [
        _tensor("a", (16,), 0, 0),
        _tensor("b", (16,), 0, 0),
    ]
    header = b"GGUF" + _u32(3) + _u64(2) + _u64(2)
    header += b"".join(metadata) + b"".join(tensor_records)
    data_start = (len(header) + 31) & ~31
    blob = bytes((i * 3) & 0xFF for i in range(64))
    data = header + bytes(data_start - len(header)) + blob
    ground = _representation(tmp_path / "alias.gguf", data)
    store = MemoryObjectStore()
    snapshot = PackedGGUFWeightSnapshot.ingest(ground, tmp_path / "alias.gguf", store)
    assert snapshot.manifest_for("a").content_digest == snapshot.manifest_for("b").content_digest
    assert snapshot.observe_block(store, "b", row=0, block_in_row=0)["raw_hex"] == blob[:4].hex()
