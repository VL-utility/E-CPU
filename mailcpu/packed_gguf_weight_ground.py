"""Packed GGUF-001 weights as exact E-CPU-addressable parameter objects.

This is a packed-byte Model Weight Ground, not a scalar floating-point MWS
snapshot. It binds an admitted GGUF Representation Ground to exact raw tensor
byte objects in the existing ComputationalObjectStore. Block navigation
returns original encoded bytes only; no dequantization or neural semantics are
assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
from typing import Any, BinaryIO

from .computational_objects import ComputationalObjectManifest
from .gguf_model_ground import (
    CODEC_REGISTRY_SCHEMA,
    GGML_TYPES,
    GGUFRepresentationGround,
    GGUFTensorEntry,
    file_stat_signature,
)

SCHEMA = "mailcpu.packed-gguf-weight-ground.v1"
SPACE_SCHEMA = SCHEMA + ".space"
SNAPSHOT_SCHEMA = SCHEMA + ".snapshot"
MAX_U64 = (1 << 64) - 1
HASH_CHUNK_BYTES = 1024 * 1024


class PackedWeightGroundRefused(ValueError):
    """Packed tensor bytes do not match their admitted GGUF representation Ground."""


def _digest(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise PackedWeightGroundRefused(f"{label} must be lowercase SHA-256 hex")
    return value


def _canonical_bytes(value: Any) -> bytes:
    import json
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise PackedWeightGroundRefused("packed Ground is not canonical JSON") from exc


@dataclass(frozen=True, slots=True)
class PackedGGUFTensorSpace:
    """Logical coordinates and exact packed-byte geometry for one GGUF tensor."""

    name: str
    dimensions_ggml_order: tuple[int, ...]
    type_id: int
    type_name: str
    block_elements: int
    block_bytes: int
    row_bytes: int
    row_count: int
    encoded_bytes: int
    tensor_file_offset: int
    alias_of: str | None = None

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or "\x00" in self.name:
            raise PackedWeightGroundRefused("tensor name must be non-empty text")
        dimensions = tuple(self.dimensions_ggml_order)
        if not 1 <= len(dimensions) <= 4 or any(
            type(d) is not int or not 1 <= d <= (1 << 63) - 1 for d in dimensions
        ):
            raise PackedWeightGroundRefused("packed tensor dimensions are invalid")
        if type(self.type_id) is not int or self.type_id < 0:
            raise PackedWeightGroundRefused("GGML type ID is invalid")
        expected_name, expected_block_elements, expected_block_bytes = GGML_TYPES.get(
            self.type_id, (f"UNKNOWN_{self.type_id}", None, None)
        )
        if (
            expected_block_elements is None
            or self.type_name != expected_name
            or self.block_elements != expected_block_elements
            or self.block_bytes != expected_block_bytes
        ):
            raise PackedWeightGroundRefused("packed tensor codec differs from the pinned GGML registry")
        for name, value in (
            ("block_elements", self.block_elements),
            ("block_bytes", self.block_bytes),
            ("row_bytes", self.row_bytes),
            ("row_count", self.row_count),
            ("encoded_bytes", self.encoded_bytes),
            ("tensor_file_offset", self.tensor_file_offset),
        ):
            if type(value) is not int or value < 0:
                raise PackedWeightGroundRefused(f"{name} must be a nonnegative integer")
        if self.block_elements < 1 or self.block_bytes < 1 or self.row_count < 1:
            raise PackedWeightGroundRefused("packed block geometry must be positive")
        if dimensions[0] % self.block_elements:
            raise PackedWeightGroundRefused("contiguous tensor dimension is not block-divisible")
        expected_rows = _checked_product(dimensions[1:], "packed tensor row count") if len(dimensions) > 1 else 1
        expected_row_bytes = (dimensions[0] // self.block_elements) * self.block_bytes
        expected_bytes = _checked_product((expected_row_bytes, expected_rows), "packed tensor byte size")
        if self.row_count != expected_rows or self.row_bytes != expected_row_bytes or self.encoded_bytes != expected_bytes:
            raise PackedWeightGroundRefused("packed tensor geometry differs from GGUF codec law")
        if self.tensor_file_offset > MAX_U64 - self.encoded_bytes:
            raise PackedWeightGroundRefused("packed tensor absolute extent overflows u64")
        if self.alias_of is not None and (type(self.alias_of) is not str or not self.alias_of):
            raise PackedWeightGroundRefused("alias_of must be absent or a tensor name")
        object.__setattr__(self, "dimensions_ggml_order", dimensions)

    @classmethod
    def from_gguf_tensor(cls, tensor: GGUFTensorEntry) -> "PackedGGUFTensorSpace":
        if not isinstance(tensor, GGUFTensorEntry):
            raise TypeError("tensor must be a GGUFTensorEntry")
        if (
            tensor.block_elements is None
            or tensor.block_bytes is None
            or tensor.encoded_bytes is None
            or tensor.layout_status not in {"verified", "exact-alias"}
        ):
            raise PackedWeightGroundRefused(
                f"tensor {tensor.name!r} has no fully verified packed byte layout"
            )
        rows = 1
        for dimension in tensor.dimensions[1:]:
            if rows > MAX_U64 // dimension:
                raise PackedWeightGroundRefused("packed tensor row count overflows u64")
            rows *= dimension
        row_bytes = (tensor.dimensions[0] // tensor.block_elements) * tensor.block_bytes
        return cls(
            name=tensor.name,
            dimensions_ggml_order=tensor.dimensions,
            type_id=tensor.type_id,
            type_name=tensor.type_name,
            block_elements=tensor.block_elements,
            block_bytes=tensor.block_bytes,
            row_bytes=row_bytes,
            row_count=rows,
            encoded_bytes=tensor.encoded_bytes,
            tensor_file_offset=tensor.file_offset,
            alias_of=tensor.alias_of,
        )

    @property
    def blocks_per_row(self) -> int:
        return self.dimensions_ggml_order[0] // self.block_elements

    @property
    def total_blocks(self) -> int:
        return self.blocks_per_row * self.row_count

    def block_byte_offset(self, row: int, block_in_row: int) -> int:
        if type(row) is not int or not 0 <= row < self.row_count:
            raise PackedWeightGroundRefused("packed tensor row coordinate is outside the tensor")
        if type(block_in_row) is not int or not 0 <= block_in_row < self.blocks_per_row:
            raise PackedWeightGroundRefused("packed block coordinate is outside the row")
        return row * self.row_bytes + block_in_row * self.block_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimensions_ggml_order": list(self.dimensions_ggml_order),
            "dimension_order": "ne[0]-innermost-contiguous",
            "type_id": self.type_id,
            "type_name": self.type_name,
            "block_elements": self.block_elements,
            "block_bytes": self.block_bytes,
            "blocks_per_row": self.blocks_per_row,
            "row_bytes": self.row_bytes,
            "row_count": self.row_count,
            "total_blocks": self.total_blocks,
            "encoded_bytes": self.encoded_bytes,
            "tensor_file_offset": self.tensor_file_offset,
            "alias_of": self.alias_of,
            "value_semantics": "raw-packed-code-and-scale-bits",
            "dequantization_performed": False,
        }


@dataclass(frozen=True, slots=True)
class PackedGGUFParameterSpace:
    """Exact packed coordinate system induced by one admitted GGUF representation."""

    representation_digest: str
    source_content_digest: str
    gguf_version: int
    codec_registry_schema: str
    tensors: tuple[PackedGGUFTensorSpace, ...]

    def __post_init__(self) -> None:
        _digest(self.representation_digest, "representation digest")
        _digest(self.source_content_digest, "source content digest")
        if type(self.gguf_version) is not int or self.gguf_version not in (2, 3):
            raise PackedWeightGroundRefused("only GGUF v2/v3 parameter spaces are admitted")
        if self.codec_registry_schema != CODEC_REGISTRY_SCHEMA:
            raise PackedWeightGroundRefused("codec registry schema differs from the pinned GGUF Ground")
        tensors = tuple(self.tensors)
        if not tensors or any(not isinstance(t, PackedGGUFTensorSpace) for t in tensors):
            raise PackedWeightGroundRefused("parameter space requires typed packed tensors")
        if len({t.name for t in tensors}) != len(tensors):
            raise PackedWeightGroundRefused("packed tensor names must be unique")
        if tuple(sorted(tensors, key=lambda t: t.name)) != tensors:
            raise PackedWeightGroundRefused("packed tensors must be sorted by name")
        by_name = {tensor.name: tensor for tensor in tensors}
        for tensor in tensors:
            if tensor.alias_of is None:
                continue
            target = by_name.get(tensor.alias_of)
            if target is None or target.name == tensor.name:
                raise PackedWeightGroundRefused("packed alias target is absent or self-referential")
            if (
                target.alias_of is not None
                or target.tensor_file_offset != tensor.tensor_file_offset
                or target.encoded_bytes != tensor.encoded_bytes
                or target.type_id != tensor.type_id
                or target.dimensions_ggml_order != tensor.dimensions_ggml_order
                or target.block_elements != tensor.block_elements
                or target.block_bytes != tensor.block_bytes
            ):
                raise PackedWeightGroundRefused("packed alias does not reference the identical original tensor span")
        object.__setattr__(self, "tensors", tensors)

    @classmethod
    def from_representation(cls, ground: GGUFRepresentationGround) -> "PackedGGUFParameterSpace":
        if not isinstance(ground, GGUFRepresentationGround):
            raise TypeError("ground must be a GGUFRepresentationGround")
        if not ground.is_single_file_model:
            raise PackedWeightGroundRefused("split GGUF files require a complete shard-set Ground")
        if not ground.tensor_layout_complete:
            raise PackedWeightGroundRefused("GGUF tensor layout contains unknown/retired codecs")
        tensors = tuple(sorted(
            (PackedGGUFTensorSpace.from_gguf_tensor(t) for t in ground.tensors),
            key=lambda t: t.name,
        ))
        return cls(
            representation_digest=ground.descriptor_digest,
            source_content_digest=ground.source_content_digest,
            gguf_version=ground.gguf_version,
            codec_registry_schema=ground.codec_registry_schema,
            tensors=tensors,
        )

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            SPACE_SCHEMA.encode("utf-8") + b"\x00" + _canonical_bytes(self.to_dict())
        ).hexdigest()

    def tensor(self, name: str) -> PackedGGUFTensorSpace:
        for tensor in self.tensors:
            if tensor.name == name:
                return tensor
        raise PackedWeightGroundRefused("tensor is absent from packed parameter space")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SPACE_SCHEMA,
            "representation_digest": self.representation_digest,
            "source_content_digest": self.source_content_digest,
            "gguf_version": self.gguf_version,
            "codec_registry_schema": self.codec_registry_schema,
            "tensor_count": len(self.tensors),
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "semantics": "exact-packed-byte-coordinate-space",
            "no_dequantization": True,
            "no_neural_execution": True,
        }


@dataclass(frozen=True, slots=True)
class PackedGGUFWeightSnapshot:
    """Exact packed tensor content manifests bound to one representation/parameter space."""

    space: PackedGGUFParameterSpace
    manifests: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.space, PackedGGUFParameterSpace):
            raise PackedWeightGroundRefused("snapshot requires a packed GGUF parameter space")
        pairs = tuple(self.manifests)
        if len(pairs) != len(self.space.tensors):
            raise PackedWeightGroundRefused("packed snapshot does not cover every declared tensor")
        for (name, manifest), tensor in zip(pairs, self.space.tensors):
            if name != tensor.name:
                raise PackedWeightGroundRefused("packed snapshot tensor order differs from parameter space")
            if not isinstance(manifest, ComputationalObjectManifest):
                raise PackedWeightGroundRefused("packed snapshot requires typed E-CPU ComputationalObjectManifest objects")
            if manifest.media_type != "application/octet-stream" or manifest.size_bytes != tensor.encoded_bytes:
                raise PackedWeightGroundRefused("packed tensor object type/size differs from the GGUF extent")
            _digest(manifest.content_digest, "packed tensor object content digest")
            _digest(manifest.manifest_digest, "packed tensor object manifest digest")
        object.__setattr__(self, "manifests", pairs)

    @classmethod
    def ingest(
        cls,
        ground: GGUFRepresentationGround,
        path: str | os.PathLike[str],
        store: Any,
        *,
        expected_stat_signature: tuple[int, int, int, int, int] | None = None,
    ) -> "PackedGGUFWeightSnapshot":
        """Verify the source object, then stream each packed tensor into E-CPU's object store."""
        space = PackedGGUFParameterSpace.from_representation(ground)
        source = Path(path)
        if source.is_symlink():
            raise PackedWeightGroundRefused("GGUF source path must not be a symlink")
        try:
            source = source.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise PackedWeightGroundRefused("GGUF source path cannot be resolved") from exc
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(source, flags)
        except OSError as exc:
            raise PackedWeightGroundRefused(f"cannot open GGUF weight source: {exc}") from exc

        owned_fd: int | None = fd
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size != ground.source_size_bytes:
                raise PackedWeightGroundRefused("weight source is not the admitted regular file size")
            before_signature = file_stat_signature(before)
            if expected_stat_signature is not None and before_signature != expected_stat_signature:
                raise PackedWeightGroundRefused("GGUF source stat signature differs from admitted source")
            with os.fdopen(fd, "rb", closefd=True) as stream:
                owned_fd = None
                digest = hashlib.sha256()
                stream.seek(0)
                while block := stream.read(HASH_CHUNK_BYTES):
                    digest.update(block)
                if digest.hexdigest() != ground.source_content_digest:
                    raise PackedWeightGroundRefused("GGUF weight bytes differ from the admitted representation source")
                if file_stat_signature(os.fstat(stream.fileno())) != before_signature:
                    raise PackedWeightGroundRefused("GGUF source changed while its full digest was verified")

                manifests: dict[str, Any] = {}
                for tensor in space.tensors:
                    stream.seek(tensor.tensor_file_offset)
                    manifest = store.put_stream(stream, tensor.encoded_bytes)
                    if getattr(manifest, "size_bytes", None) != tensor.encoded_bytes:
                        raise PackedWeightGroundRefused(f"object store returned wrong byte extent for {tensor.name!r}")
                    manifests[tensor.name] = manifest
                if file_stat_signature(os.fstat(stream.fileno())) != before_signature:
                    raise PackedWeightGroundRefused("GGUF source changed while packed tensor objects were stored")
                return cls(space, tuple((t.name, manifests[t.name]) for t in space.tensors))
        finally:
            if owned_fd is not None:
                os.close(owned_fd)

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            SNAPSHOT_SCHEMA.encode("utf-8") + b"\x00" + _canonical_bytes({
                "representation_digest": self.space.representation_digest,
                "parameter_space_digest": self.space.digest,
                "tensor_content": [[name, manifest.content_digest] for name, manifest in self.manifests],
            })
        ).hexdigest()

    def manifest_for(self, name: str) -> Any:
        for tensor_name, manifest in self.manifests:
            if tensor_name == name:
                return manifest
        raise PackedWeightGroundRefused("tensor is absent from packed snapshot")

    def observe_block(
        self,
        store: Any,
        name: str,
        *,
        row: int,
        block_in_row: int,
    ) -> dict[str, Any]:
        """Return one exact encoded GGML block; it is not a dequantized scalar tensor."""
        tensor = self.space.tensor(name)
        byte_offset = tensor.block_byte_offset(row, block_in_row)
        raw = store.read_range(self.manifest_for(name), byte_offset, tensor.block_bytes)
        if not isinstance(raw, bytes) or len(raw) != tensor.block_bytes:
            raise PackedWeightGroundRefused("object store did not return an exact packed block")
        return {
            "schema": SCHEMA + ".block-observation",
            "snapshot_identity": self.identity,
            "parameter_space_digest": self.space.digest,
            "representation_digest": self.space.representation_digest,
            "source_content_digest": self.space.source_content_digest,
            "tensor": name,
            "type_id": tensor.type_id,
            "type_name": tensor.type_name,
            "dimensions_ggml_order": list(tensor.dimensions_ggml_order),
            "row": row,
            "block_in_row": block_in_row,
            "logical_element_start": block_in_row * tensor.block_elements,
            "logical_element_count": tensor.block_elements,
            "tensor_byte_offset": byte_offset,
            "tensor_file_offset": tensor.tensor_file_offset + byte_offset,
            "block_bytes": tensor.block_bytes,
            "raw_hex": raw.hex(),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "value_semantics": "raw-packed-code-and-scale-bits",
            "dequantization_performed": False,
        }

    def tensor_raw(self, store: Any, name: str, *, max_bytes: int = 1 << 20) -> bytes:
        tensor = self.space.tensor(name)
        if type(max_bytes) is not int or max_bytes < 0 or tensor.encoded_bytes > max_bytes:
            raise PackedWeightGroundRefused("packed tensor exceeds explicit materialization budget")
        raw = store.read_range(self.manifest_for(name), 0, tensor.encoded_bytes)
        if not isinstance(raw, bytes) or len(raw) != tensor.encoded_bytes:
            raise PackedWeightGroundRefused("object store did not return the exact tensor bytes")
        return raw

    def verify_all(self, store: Any) -> bool:
        return all(store.verify(manifest) for _, manifest in self.manifests)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SNAPSHOT_SCHEMA,
            "identity": self.identity,
            "parameter_space": self.space.to_dict(),
            "manifests": {name: manifest.to_dict() for name, manifest in self.manifests},
            "snapshot_semantics": "exact-packed-gguf-tensor-bytes",
            "dequantization_performed": False,
            "neural_execution_performed": False,
        }
