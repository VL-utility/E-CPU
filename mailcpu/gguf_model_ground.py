"""GGUF-001: bounded, metadata-only GGUF representation Ground.

This reader records exact file/source identity, GGUF metadata coordinates,
tensor dimensions, packed-codec geometry, and byte spans. It does not decode
quantized weights, validate tokenizer semantics, execute a model, or prove
that any backend implements the represented architecture.

The codec table is pinned to ggml-org/ggml include/ggml.h and src/ggml.c.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
from types import MappingProxyType
from typing import Any, BinaryIO, Mapping, Sequence


SCHEMA = "mailcpu.gguf-representation-ground.v1"
GGUF_SPEC_REPOSITORY = "ggml-org/ggml"
GGUF_SPEC_REVISION = "bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4"
GGUF_SPEC_PATH = "docs/gguf.md"
GGUF_SPEC_BLOB_SHA = "cafc1c2709a2bbb714bf1ea3aca960508fb07ab3"
GGML_REGISTRY_PATH = "include/ggml.h"
GGML_REGISTRY_BLOB_SHA = "0007fa18f80ed2f5d4bfee0cb36383d0c84201cf"
GGML_LAYOUT_PATH = "src/ggml.c"
GGML_LAYOUT_BLOB_SHA = "126167098cfacdde48e82b5c1955b69a68d8ee2a"
CODEC_REGISTRY_SCHEMA = "mailcpu.ggml-type-layout.v1"

DEFAULT_ALIGNMENT = 32
MAX_ALIGNMENT = 1 << 20
MAX_METADATA_COUNT = 100_000
MAX_TENSOR_COUNT = 262_144
MAX_KEY_BYTES = 65_535
MAX_TENSOR_NAME_BYTES = 64
MAX_ARRAY_ITEMS = 2_000_000
MAX_ARRAY_DEPTH = 16
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_DIMENSIONS = 4
MAX_U64 = (1 << 64) - 1

# (GGML type name, elements per block, bytes per block).
# Retired entries are named, but deliberately have no byte-layout descriptor.
GGML_TYPES: dict[int, tuple[str, int | None, int | None]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    4: ("RETIRED_Q4_2", None, None),
    5: ("RETIRED_Q4_3", None, None),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    31: ("RETIRED_Q4_0_4_4", None, None),
    32: ("RETIRED_Q4_0_4_8", None, None),
    33: ("RETIRED_Q4_0_8_8", None, None),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    36: ("RETIRED_IQ4_NL_4_4", None, None),
    37: ("RETIRED_IQ4_NL_4_8", None, None),
    38: ("RETIRED_IQ4_NL_8_8", None, None),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}
GGML_RETIRED_CODES = frozenset({4, 5, 31, 32, 33, 36, 37, 38})


class GGUFGroundRefused(ValueError):
    """The file or its representation exceeds this reader's declared contract."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GGUFGroundRefused("Ground data is not canonical finite JSON") from exc


def _require_sha256(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise GGUFGroundRefused(f"{label} must be lowercase SHA-256 hex")
    return value


def _checked_add(a: int, b: int, label: str) -> int:
    if type(a) is not int or type(b) is not int or a < 0 or b < 0 or a > MAX_U64 - b:
        raise GGUFGroundRefused(f"{label} overflows the GGUF u64 address space")
    return a + b


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0 or alignment & (alignment - 1):
        raise GGUFGroundRefused("GGUF alignment must be a positive power of two")
    return _checked_add(value, (-value) & (alignment - 1), "aligned header end")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def file_stat_signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """Transient race-detection tuple; intentionally not part of representation identity."""
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


class _Cursor:
    def __init__(self, stream: BinaryIO, *, file_size: int, limit: int, byte_order: str):
        self.stream = stream
        self.file_size = file_size
        self.limit = limit
        self.byte_order = byte_order
        self.position = 0

    def read(self, size: int, label: str = "GGUF field") -> bytes:
        if type(size) is not int or size < 0:
            raise GGUFGroundRefused(f"invalid {label} length")
        end = _checked_add(self.position, size, f"{label} range")
        if end > self.limit:
            raise GGUFGroundRefused(f"{label} exceeds the bounded GGUF header region")
        self.stream.seek(self.position)
        data = self.stream.read(size)
        if len(data) != size:
            raise GGUFGroundRefused(f"truncated {label}")
        self.position = end
        return data

    def skip(self, size: int, label: str = "GGUF value") -> None:
        end = _checked_add(self.position, size, f"{label} range")
        if end > self.limit:
            raise GGUFGroundRefused(f"{label} exceeds the bounded GGUF header region")
        self.position = end

    def u32(self, label: str = "u32") -> int:
        return struct.unpack(self.byte_order + "I", self.read(4, label))[0]

    def u64(self, label: str = "u64") -> int:
        return struct.unpack(self.byte_order + "Q", self.read(8, label))[0]

    def gguf_string(self, *, max_bytes: int, label: str) -> bytes:
        length = self.u64(label + " length")
        if length > max_bytes:
            raise GGUFGroundRefused(f"{label} exceeds its declared byte limit")
        data = self.read(length, label)
        if b"\x00" in data:
            raise GGUFGroundRefused(f"{label} contains an embedded NUL")
        return data


_META_WIDTHS = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
_META_NAMES = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32", 5: "INT32",
    6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY", 10: "UINT64",
    11: "INT64", 12: "FLOAT64",
}
_QWEN3_INTEGER_KEYS = {
    "qwen3.block_count",
    "qwen3.context_length",
    "qwen3.embedding_length",
    "qwen3.feed_forward_length",
    "qwen3.attention.head_count",
    "qwen3.attention.head_count_kv",
    "qwen3.attention.key_length",
    "qwen3.attention.value_length",
}
_QWEN3_FLOAT_KEYS = {
    "qwen3.attention.layer_norm_rms_epsilon",
    "qwen3.rope.freq_base",
}
_QWEN3_MOE_INTEGER_KEYS = {
    "qwen3moe.block_count",
    "qwen3moe.context_length",
    "qwen3moe.embedding_length",
    "qwen3moe.feed_forward_length",
    "qwen3moe.expert_feed_forward_length",
    "qwen3moe.expert_count",
    "qwen3moe.expert_used_count",
    "qwen3moe.attention.head_count",
    "qwen3moe.attention.head_count_kv",
    "qwen3moe.attention.key_length",
    "qwen3moe.attention.value_length",
}
_QWEN3_MOE_FLOAT_KEYS = {
    "qwen3moe.attention.layer_norm_rms_epsilon",
    "qwen3moe.rope.freq_base",
}
_QWEN3_MOE_STRING_KEYS = {
    "qwen3moe.hidden_activation",
}
_QWEN3_MOE_BOOL_KEYS = {
    "qwen3moe.expert_weights_norm",
}
_SELECTED_STRING_KEYS = {
    "general.architecture", "general.name", "general.basename",
    *_QWEN3_MOE_STRING_KEYS,
}
_SELECTED_INTEGER_KEYS = {
    "general.alignment", "split.no", "split.count", "general.file_type",
    "general.quantization_version", *_QWEN3_INTEGER_KEYS, *_QWEN3_MOE_INTEGER_KEYS,
}
_SELECTED_FLOAT_KEYS = _QWEN3_FLOAT_KEYS | _QWEN3_MOE_FLOAT_KEYS
_SELECTED_BOOL_KEYS = _QWEN3_MOE_BOOL_KEYS
_SELECTED_ARRAY_KEYS = {
    "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores", "tokenizer.ggml.added_tokens",
}
_SCALAR_FORMATS = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "B", 10: "Q", 11: "q", 12: "d",
}


@dataclass(frozen=True, slots=True)
class GGUFMetadataEntry:
    key: str
    value_type: int
    value_offset: int
    value_bytes: int
    array_element_type: int | None = None
    array_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value_type": self.value_type,
            "value_type_name": _META_NAMES.get(self.value_type, f"UNKNOWN_{self.value_type}"),
            "value_offset": self.value_offset,
            "value_bytes": self.value_bytes,
            "array_element_type": self.array_element_type,
            "array_count": self.array_count,
        }


@dataclass(frozen=True, slots=True)
class GGUFTensorEntry:
    name: str
    dimensions: tuple[int, ...]
    type_id: int
    type_name: str
    block_elements: int | None
    block_bytes: int | None
    encoded_bytes: int | None
    tensor_offset: int
    file_offset: int
    layout_status: str
    alias_of: str | None = None

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name or "\x00" in self.name:
            raise GGUFGroundRefused("tensor name must be non-empty text without NUL")
        dimensions = tuple(self.dimensions)
        if not 1 <= len(dimensions) <= MAX_DIMENSIONS:
            raise GGUFGroundRefused("tensor rank is outside the supported range")
        if any(type(d) is not int or d < 1 or d > (1 << 63) - 1 for d in dimensions):
            raise GGUFGroundRefused("tensor dimensions must be positive signed-63-bit values")
        if type(self.type_id) is not int or not 0 <= self.type_id <= 0xFFFFFFFF:
            raise GGUFGroundRefused("tensor type ID is invalid")
        expected_name, expected_block_elements, expected_block_bytes = GGML_TYPES.get(
            self.type_id, (f"UNKNOWN_{self.type_id}", None, None)
        )
        if self.type_name != expected_name:
            raise GGUFGroundRefused("tensor type name differs from the pinned GGML registry")
        if (
            self.block_elements != expected_block_elements
            or self.block_bytes != expected_block_bytes
            or (self.block_elements is not None and type(self.block_elements) is not int)
            or (self.block_bytes is not None and type(self.block_bytes) is not int)
        ):
            raise GGUFGroundRefused("tensor block geometry differs from the pinned GGML registry")
        if type(self.tensor_offset) is not int or self.tensor_offset < 0:
            raise GGUFGroundRefused("tensor-relative offset must be nonnegative")
        if type(self.file_offset) is not int or self.file_offset < 0:
            raise GGUFGroundRefused("tensor file offset must be nonnegative")
        if self.alias_of is not None and (type(self.alias_of) is not str or not self.alias_of):
            raise GGUFGroundRefused("tensor alias target must be absent or a tensor name")
        if expected_block_elements is None:
            if self.encoded_bytes is not None or self.layout_status != "unknown-codec" or self.alias_of is not None:
                raise GGUFGroundRefused("unknown/retired tensor codec must remain opaque")
        else:
            if dimensions[0] % expected_block_elements:
                raise GGUFGroundRefused("tensor contiguous dimension is not block-divisible")
            rows = math.prod(dimensions[1:]) if len(dimensions) > 1 else 1
            expected_bytes = (dimensions[0] // expected_block_elements) * expected_block_bytes * rows
            if (
                expected_bytes > MAX_U64
                or type(self.encoded_bytes) is not int
                or self.encoded_bytes != expected_bytes
            ):
                raise GGUFGroundRefused("tensor encoded byte extent differs from the pinned codec law")
            if self.layout_status not in {"verified", "exact-alias"}:
                raise GGUFGroundRefused("known tensor codec must have a verified byte layout")
            if (self.layout_status == "exact-alias") != (self.alias_of is not None):
                raise GGUFGroundRefused("tensor alias metadata and layout status disagree")
        object.__setattr__(self, "dimensions", dimensions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dimensions_ggml_order": list(self.dimensions),
            "dimension_order": "ne[0]-innermost-contiguous",
            "type_id": self.type_id,
            "type_name": self.type_name,
            "block_elements": self.block_elements,
            "block_bytes": self.block_bytes,
            "encoded_bytes": self.encoded_bytes,
            "tensor_offset": self.tensor_offset,
            "file_offset": self.file_offset,
            "layout_status": self.layout_status,
            "alias_of": self.alias_of,
        }


@dataclass(frozen=True, slots=True)
class GGUFRepresentationGround:
    """Immutable description of one exact GGUF file representation.

    The source digest must be supplied from an already verified artifact
    manifest. This reader does not hash the full weight file or authenticate
    its origin; it independently checks the structural header and confirms the
    file identity did not change during header inspection.
    """

    source_content_digest: str
    source_size_bytes: int
    gguf_version: int
    byte_order: str
    alignment: int
    tensor_data_offset: int
    tensor_data_bytes: int
    architecture: str | None
    shard_index: int
    shard_count: int
    selected_metadata: Mapping[str, Any]
    metadata_inventory: tuple[GGUFMetadataEntry, ...]
    tensors: tuple[GGUFTensorEntry, ...]
    codec_registry_schema: str = CODEC_REGISTRY_SCHEMA
    gguf_spec_revision: str = GGUF_SPEC_REVISION
    gguf_spec_blob_sha: str = GGUF_SPEC_BLOB_SHA
    ggml_registry_blob_sha: str = GGML_REGISTRY_BLOB_SHA
    ggml_layout_blob_sha: str = GGML_LAYOUT_BLOB_SHA

    def __post_init__(self) -> None:
        _require_sha256(self.source_content_digest, "source content digest")
        if type(self.source_size_bytes) is not int or self.source_size_bytes < 24:
            raise GGUFGroundRefused("source_size_bytes is invalid")
        if type(self.gguf_version) is not int or self.gguf_version not in (2, 3):
            raise GGUFGroundRefused("only GGUF v2 and v3 are admitted")
        if self.byte_order not in ("little", "big"):
            raise GGUFGroundRefused("invalid GGUF byte order")
        if self.byte_order == "big" and self.gguf_version < 3:
            raise GGUFGroundRefused("big-endian GGUF requires structural version 3")
        if type(self.alignment) is not int or self.alignment < 1 or self.alignment > MAX_ALIGNMENT or self.alignment & (self.alignment - 1):
            raise GGUFGroundRefused("alignment is outside the admitted power-of-two range")
        if type(self.tensor_data_offset) is not int or not 24 <= self.tensor_data_offset <= self.source_size_bytes:
            raise GGUFGroundRefused("tensor data offset is outside the source file")
        if type(self.tensor_data_bytes) is not int or self.tensor_data_bytes != self.source_size_bytes - self.tensor_data_offset:
            raise GGUFGroundRefused("tensor data span disagrees with source byte length")
        if self.tensor_data_offset % self.alignment:
            raise GGUFGroundRefused("tensor data offset is not aligned to the declared GGUF alignment")
        if (
            self.codec_registry_schema != CODEC_REGISTRY_SCHEMA
            or self.gguf_spec_revision != GGUF_SPEC_REVISION
            or self.gguf_spec_blob_sha != GGUF_SPEC_BLOB_SHA
            or self.ggml_registry_blob_sha != GGML_REGISTRY_BLOB_SHA
            or self.ggml_layout_blob_sha != GGML_LAYOUT_BLOB_SHA
        ):
            raise GGUFGroundRefused("representation codec registry provenance differs from the parser's pinned sources")
        if type(self.shard_index) is not int or self.shard_index < 0:
            raise GGUFGroundRefused("split shard index must be nonnegative")
        if type(self.shard_count) is not int or self.shard_count < 1 or self.shard_index >= self.shard_count:
            raise GGUFGroundRefused("split shard index/count are inconsistent")
        if self.architecture is not None and (type(self.architecture) is not str or not self.architecture):
            raise GGUFGroundRefused("architecture must be absent or non-empty text")
        if not isinstance(self.selected_metadata, Mapping):
            raise GGUFGroundRefused("selected metadata must be a mapping")
        metadata = tuple(self.metadata_inventory)
        tensors = tuple(self.tensors)
        if not all(isinstance(entry, GGUFMetadataEntry) for entry in metadata):
            raise GGUFGroundRefused("metadata inventory must contain typed GGUF entries")
        if not tensors or not all(isinstance(tensor, GGUFTensorEntry) for tensor in tensors):
            raise GGUFGroundRefused("tensor inventory must contain typed tensor entries")
        if len({entry.key for entry in metadata}) != len(metadata):
            raise GGUFGroundRefused("metadata inventory contains duplicate keys")
        for entry in metadata:
            if (
                type(entry.key) is not str or not entry.key or not entry.key.isascii()
                or type(entry.value_type) is not int or entry.value_type not in _META_NAMES
                or type(entry.value_offset) is not int or entry.value_offset < 0
                or type(entry.value_bytes) is not int or entry.value_bytes < 0
                or entry.value_offset > self.tensor_data_offset - entry.value_bytes
                or (
                    entry.array_element_type is not None
                    and (type(entry.array_element_type) is not int or entry.array_element_type not in _META_NAMES)
                )
                or (
                    entry.array_count is not None
                    and (type(entry.array_count) is not int or not 0 <= entry.array_count <= MAX_ARRAY_ITEMS)
                )
                or ((entry.array_element_type is None) != (entry.array_count is None))
            ):
                raise GGUFGroundRefused("metadata inventory entry is outside the admitted header or type registry")
        if len({tensor.name for tensor in tensors}) != len(tensors):
            raise GGUFGroundRefused("tensor inventory contains duplicate names")
        if self.selected_metadata.get("general.architecture") != self.architecture:
            if self.architecture is not None or "general.architecture" in self.selected_metadata:
                raise GGUFGroundRefused("architecture label differs from selected GGUF metadata")
        selected_alignment = self.selected_metadata.get("general.alignment", DEFAULT_ALIGNMENT)
        selected_split_count = self.selected_metadata.get("split.count", 1)
        selected_split_index = self.selected_metadata.get("split.no", 0)
        if type(selected_alignment) is not int or selected_alignment != self.alignment:
            raise GGUFGroundRefused("selected GGUF alignment differs from representation alignment")
        if type(selected_split_count) is not int or selected_split_count != self.shard_count:
            raise GGUFGroundRefused("split count differs from selected GGUF metadata")
        if type(selected_split_index) is not int or selected_split_index != self.shard_index:
            raise GGUFGroundRefused("split index differs from selected GGUF metadata")

        spans: dict[tuple[int, int], list[GGUFTensorEntry]] = {}
        for tensor in tensors:
            if tensor.tensor_offset % self.alignment:
                raise GGUFGroundRefused(f"tensor {tensor.name!r} is not aligned")
            absolute = _checked_add(self.tensor_data_offset, tensor.tensor_offset, "tensor absolute file offset")
            if tensor.file_offset != absolute or tensor.tensor_offset >= self.tensor_data_bytes:
                raise GGUFGroundRefused(f"tensor {tensor.name!r} file address differs from the GGUF data span")
            if tensor.encoded_bytes is not None:
                end = _checked_add(tensor.tensor_offset, tensor.encoded_bytes, "tensor encoded extent")
                if end > self.tensor_data_bytes:
                    raise GGUFGroundRefused(f"tensor {tensor.name!r} extends beyond the GGUF data span")
                spans.setdefault((tensor.tensor_offset, end), []).append(tensor)

        ordered_spans = sorted(spans.items(), key=lambda item: (item[0][0], item[0][1]))
        previous_end = -1
        previous_span: tuple[int, int] | None = None
        for span, entries in ordered_spans:
            start, end = span
            if start < previous_end and span != previous_span:
                raise GGUFGroundRefused("tensor inventory contains partially overlapping extents")
            if len(entries) > 1:
                first = next((entry for entry in entries if entry.layout_status == "verified"), None)
                if first is None or first.alias_of is not None:
                    raise GGUFGroundRefused("exact alias group must have one original tensor entry")
                for entry in entries:
                    if entry is first:
                        continue
                    if (
                        entry.layout_status != "exact-alias"
                        or entry.alias_of != first.name
                        or entry.type_id != first.type_id
                        or entry.dimensions != first.dimensions
                    ):
                        raise GGUFGroundRefused("exact tensor alias does not reference its identical source span")
            elif entries[0].layout_status == "exact-alias":
                raise GGUFGroundRefused("exact alias has no matching original tensor entry")
            previous_end = max(previous_end, end)
            previous_span = span

        object.__setattr__(self, "selected_metadata", _freeze(_plain(self.selected_metadata)))
        object.__setattr__(self, "metadata_inventory", metadata)
        object.__setattr__(self, "tensors", tensors)
        _canonical(self.to_dict())

    @property
    def descriptor_digest(self) -> str:
        return hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + _canonical(self.to_dict())).hexdigest()

    @property
    def known_tensor_types(self) -> tuple[str, ...]:
        return tuple(sorted({tensor.type_name for tensor in self.tensors if tensor.encoded_bytes is not None}))

    @property
    def unknown_tensor_types(self) -> tuple[str, ...]:
        return tuple(sorted({tensor.type_name for tensor in self.tensors if tensor.encoded_bytes is None}))

    @property
    def tensor_layout_complete(self) -> bool:
        return all(tensor.encoded_bytes is not None and tensor.layout_status in {"verified", "exact-alias"} for tensor in self.tensors)

    @property
    def is_single_file_model(self) -> bool:
        return self.shard_count == 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "source": {
                "content_digest": self.source_content_digest,
                "size_bytes": self.source_size_bytes,
                "scope": "complete-object",
                "authenticity": "not-established-by-content-digest",
            },
            "format": {
                "name": "GGUF",
                "version": self.gguf_version,
                "byte_order": self.byte_order,
                "alignment": self.alignment,
                "tensor_data_offset": self.tensor_data_offset,
                "tensor_data_bytes": self.tensor_data_bytes,
            },
            "model_hints": {
                "architecture": self.architecture,
                "split_index": self.shard_index,
                "split_count": self.shard_count,
            },
            "selected_metadata": _plain(self.selected_metadata),
            "metadata_inventory": [entry.to_dict() for entry in self.metadata_inventory],
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "tensor_layout_complete": self.tensor_layout_complete,
            "single_file_model": self.is_single_file_model,
            "codec_registry": {
                "schema": self.codec_registry_schema,
                "repository": GGUF_SPEC_REPOSITORY,
                "revision": self.gguf_spec_revision,
                "gguf_spec_path": GGUF_SPEC_PATH,
                "gguf_spec_blob_sha": self.gguf_spec_blob_sha,
                "ggml_registry_path": GGML_REGISTRY_PATH,
                "ggml_registry_blob_sha": self.ggml_registry_blob_sha,
                "ggml_layout_path": GGML_LAYOUT_PATH,
                "ggml_layout_blob_sha": self.ggml_layout_blob_sha,
            },
            "semantic_model_ground_admitted": False,
            "weights_fully_verified": False,
            "neural_execution_performed": False,
        }

    def tensor_address(self, name: str) -> dict[str, Any]:
        if type(name) is not str:
            raise GGUFGroundRefused("tensor name must be text")
        for tensor in self.tensors:
            if tensor.name == name:
                return {
                    "source_content_digest": self.source_content_digest,
                    "tensor": tensor.to_dict(),
                    "address_scope": "GGUF-file-relative-bytes",
                    "parameter_semantics_verified": False,
                }
        raise GGUFGroundRefused("tensor name is not present in the observed directory")

    def admission_report(
        self,
        *,
        supported_architectures: Sequence[str],
        supported_tensor_types: Sequence[str],
        require_single_file: bool = True,
    ) -> dict[str, Any]:
        """Check explicit backend capability declarations; this is not numeric qualification."""
        if isinstance(supported_architectures, (str, bytes)) or not isinstance(supported_architectures, Sequence):
            raise GGUFGroundRefused("supported_architectures must be a sequence of names")
        if isinstance(supported_tensor_types, (str, bytes)) or not isinstance(supported_tensor_types, Sequence):
            raise GGUFGroundRefused("supported_tensor_types must be a sequence of names")
        architectures = tuple(supported_architectures)
        type_names = tuple(supported_tensor_types)
        if any(type(name) is not str or not name for name in architectures):
            raise GGUFGroundRefused("supported architecture names must be non-empty text")
        if any(type(name) is not str or not name for name in type_names):
            raise GGUFGroundRefused("supported tensor type names must be non-empty text")
        reasons: list[str] = []
        if not self.architecture:
            reasons.append("general.architecture is absent")
        elif self.architecture not in architectures:
            reasons.append(f"architecture {self.architecture!r} is not declared by this backend")
        if require_single_file and not self.is_single_file_model:
            reasons.append(f"model is split across {self.shard_count} files")
        if not self.tensor_layout_complete:
            reasons.append("one or more tensor type codes have no admitted byte-layout descriptor")
        unsupported = sorted(set(self.known_tensor_types) - set(type_names))
        if unsupported:
            reasons.append("backend does not declare tensor types: " + ", ".join(unsupported))
        return {
            "admitted": not reasons,
            "reasons": reasons,
            "architecture": self.architecture,
            "known_tensor_types": list(self.known_tensor_types),
            "unknown_tensor_types": list(self.unknown_tensor_types),
            "descriptor_digest": self.descriptor_digest,
            "numeric_qualification": "not-performed",
        }

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        expected_content_digest: str,
        expected_size_bytes: int,
        expected_stat_signature: tuple[int, int, int, int, int] | None = None,
        max_header_bytes: int = MAX_HEADER_BYTES,
    ) -> "GGUFRepresentationGround":
        """Parse only the bounded metadata/tensor directory of one GGUF file."""
        _require_sha256(expected_content_digest, "expected content digest")
        if type(expected_size_bytes) is not int or expected_size_bytes < 24:
            raise GGUFGroundRefused("expected_size_bytes is invalid")
        if type(max_header_bytes) is not int or not 24 <= max_header_bytes <= 1 << 31:
            raise GGUFGroundRefused("max_header_bytes must be in [24, 2^31]")

        source = Path(path)
        if source.is_symlink():
            raise GGUFGroundRefused("GGUF source path must not be a symlink")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            fd = os.open(source, flags)
        except OSError as exc:
            raise GGUFGroundRefused(f"cannot open GGUF source: {exc}") from exc

        owned_fd: int | None = fd
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise GGUFGroundRefused("GGUF source must be a regular file")
            if before.st_size != expected_size_bytes:
                raise GGUFGroundRefused("GGUF source size differs from its admitted artifact manifest")
            signature = file_stat_signature(before)
            if expected_stat_signature is not None and signature != expected_stat_signature:
                raise GGUFGroundRefused("GGUF source changed after its artifact digest was verified")

            with os.fdopen(fd, "rb", closefd=True) as stream:
                owned_fd = None
                result = _parse_gguf_stream(
                    stream,
                    file_size=before.st_size,
                    expected_content_digest=expected_content_digest,
                    max_header_bytes=max_header_bytes,
                )
                after = os.fstat(stream.fileno())
                if file_stat_signature(after) != signature:
                    raise GGUFGroundRefused("GGUF source changed while its directory was inspected")
                return result
        finally:
            if owned_fd is not None:
                os.close(owned_fd)


def _metadata_value(cursor: _Cursor, value_type: int, *, depth: int, budget: list[int]) -> tuple[Any, int | None, int | None]:
    """Skip or decode one typed value; return scalar, array element type and count."""
    if depth > MAX_ARRAY_DEPTH:
        raise GGUFGroundRefused("nested GGUF metadata arrays exceed the depth limit")
    if value_type in _META_WIDTHS:
        width = _META_WIDTHS[value_type]
        raw = cursor.read(width, "metadata scalar")
        if value_type == 7 and raw[0] not in (0, 1):
            raise GGUFGroundRefused("GGUF BOOL metadata must be exactly 0 or 1")
        return struct.unpack(cursor.byte_order + _SCALAR_FORMATS[value_type], raw)[0], None, None
    if value_type == 8:
        raw_length = cursor.u64("metadata string length")
        cursor.skip(raw_length, "metadata string")
        return None, None, None
    if value_type == 9:
        element_type = cursor.u32("metadata array element type")
        count = cursor.u64("metadata array count")
        if element_type not in _META_NAMES:
            raise GGUFGroundRefused("GGUF metadata array has an unknown element type")
        if count > MAX_ARRAY_ITEMS:
            raise GGUFGroundRefused("GGUF metadata array exceeds the item limit")
        budget[0] += count
        if budget[0] > MAX_ARRAY_ITEMS:
            raise GGUFGroundRefused("GGUF metadata array work budget exceeded")
        if element_type in _META_WIDTHS:
            cursor.skip(count * _META_WIDTHS[element_type], "metadata array payload")
        elif element_type == 8:
            for _ in range(count):
                length = cursor.u64("metadata array string length")
                cursor.skip(length, "metadata array string")
        elif element_type == 9:
            for _ in range(count):
                _metadata_value(cursor, 9, depth=depth + 1, budget=budget)
        else:
            raise GGUFGroundRefused("unsupported GGUF array element type")
        return None, element_type, count
    raise GGUFGroundRefused(f"unknown GGUF metadata value type {value_type}")


def _read_selected_string(cursor: _Cursor, value_start: int, value_type: int, label: str) -> str:
    if value_type != 8:
        raise GGUFGroundRefused(f"{label} must use GGUF STRING metadata")
    current = cursor.position
    cursor.position = value_start
    length = cursor.u64(label + " byte length")
    raw = cursor.read(length, label)
    cursor.position = current
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise GGUFGroundRefused(f"{label} is not valid UTF-8") from exc
    if not text or "\x00" in text:
        raise GGUFGroundRefused(f"{label} must be non-empty text without NUL")
    return text


def _read_selected_integer(cursor: _Cursor, value_start: int, value_type: int, label: str) -> int:
    if value_type not in {0, 2, 4, 10}:
        raise GGUFGroundRefused(f"{label} must use an unsigned GGUF integer type")
    current = cursor.position
    cursor.position = value_start
    width = _META_WIDTHS[value_type]
    raw = cursor.read(width, label)
    cursor.position = current
    return struct.unpack(cursor.byte_order + _SCALAR_FORMATS[value_type], raw)[0]


def _read_selected_bool(cursor: _Cursor, value_start: int, value_type: int, label: str) -> bool:
    if value_type != 7:
        raise GGUFGroundRefused(f"{label} must use GGUF BOOL metadata")
    current = cursor.position
    cursor.position = value_start
    raw = cursor.read(1, label)
    cursor.position = current
    if raw[0] not in (0, 1):
        raise GGUFGroundRefused(f"{label} must be exactly 0 or 1")
    return bool(raw[0])


def _read_selected_float(cursor: _Cursor, value_start: int, value_type: int, label: str) -> float:
    if value_type not in {6, 12}:
        raise GGUFGroundRefused(f"{label} must use GGUF FLOAT32 or FLOAT64 metadata")
    current = cursor.position
    cursor.position = value_start
    width = _META_WIDTHS[value_type]
    raw = cursor.read(width, label)
    cursor.position = current
    value = struct.unpack(cursor.byte_order + _SCALAR_FORMATS[value_type], raw)[0]
    if not math.isfinite(value):
        raise GGUFGroundRefused(f"{label} must be finite")
    return float(value)


def _parse_gguf_stream(
    stream: BinaryIO,
    *,
    file_size: int,
    expected_content_digest: str,
    max_header_bytes: int,
) -> GGUFRepresentationGround:
    initial = stream.read(24)
    if len(initial) != 24 or initial[:4] != b"GGUF":
        raise GGUFGroundRefused("file does not have a complete GGUF header")
    version_le = struct.unpack("<I", initial[4:8])[0]
    version_be = struct.unpack(">I", initial[4:8])[0]
    if version_le in (2, 3):
        version, byte_order = version_le, "<"
    elif version_be in (2, 3):
        version, byte_order = version_be, ">"
    else:
        raise GGUFGroundRefused("only GGUF structural versions 2 and 3 are admitted")
    if byte_order == ">" and version < 3:
        raise GGUFGroundRefused("big-endian GGUF requires version 3")
    tensor_count, metadata_count = struct.unpack(byte_order + "QQ", initial[8:24])
    if tensor_count < 1 or tensor_count > MAX_TENSOR_COUNT:
        raise GGUFGroundRefused("GGUF tensor count is zero or exceeds the directory limit")
    if metadata_count > MAX_METADATA_COUNT:
        raise GGUFGroundRefused("GGUF metadata count exceeds the directory limit")

    cursor = _Cursor(
        stream,
        file_size=file_size,
        limit=min(file_size, max_header_bytes),
        byte_order=byte_order,
    )
    cursor.position = 24
    selected: dict[str, Any] = {}
    entries: list[GGUFMetadataEntry] = []
    keys: set[str] = set()
    budget = [0]

    for _ in range(metadata_count):
        key_bytes = cursor.gguf_string(max_bytes=MAX_KEY_BYTES, label="metadata key")
        try:
            key = key_bytes.decode("ascii", errors="strict")
        except UnicodeError as exc:
            raise GGUFGroundRefused("GGUF metadata keys must be ASCII") from exc
        if not key or key in keys:
            raise GGUFGroundRefused("GGUF metadata key is empty or duplicated")
        keys.add(key)
        value_type = cursor.u32("metadata value type")
        if value_type not in _META_NAMES:
            raise GGUFGroundRefused(f"unknown GGUF metadata value type {value_type}")
        value_offset = cursor.position
        _, array_type, array_count = _metadata_value(
            cursor, value_type, depth=0, budget=budget
        )
        value_bytes = cursor.position - value_offset

        if key in _SELECTED_STRING_KEYS:
            selected[key] = _read_selected_string(cursor, value_offset, value_type, key)
        elif key in _SELECTED_INTEGER_KEYS:
            selected[key] = _read_selected_integer(cursor, value_offset, value_type, key)
        elif key in _SELECTED_FLOAT_KEYS:
            selected[key] = _read_selected_float(cursor, value_offset, value_type, key)
        elif key in _SELECTED_BOOL_KEYS:
            selected[key] = _read_selected_bool(cursor, value_offset, value_type, key)
        elif key in _SELECTED_ARRAY_KEYS:
            if value_type != 9:
                raise GGUFGroundRefused(f"{key} must be encoded as a GGUF ARRAY")
            selected[key] = {
                "element_type": array_type,
                "element_type_name": _META_NAMES.get(array_type, f"UNKNOWN_{array_type}"),
                "count": array_count,
                "value_offset": value_offset,
                "value_bytes": value_bytes,
                "payload_verified": False,
            }

        entries.append(GGUFMetadataEntry(
            key=key,
            value_type=value_type,
            value_offset=value_offset,
            value_bytes=value_bytes,
            array_element_type=array_type,
            array_count=array_count,
        ))

    tensors: list[GGUFTensorEntry] = []
    tensor_names: set[str] = set()
    for _ in range(tensor_count):
        name_bytes = cursor.gguf_string(max_bytes=MAX_TENSOR_NAME_BYTES, label="tensor name")
        try:
            name = name_bytes.decode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise GGUFGroundRefused("tensor name is not UTF-8") from exc
        if not name or name in tensor_names:
            raise GGUFGroundRefused("tensor name is empty or duplicated")
        tensor_names.add(name)
        dimensions_count = cursor.u32("tensor dimensions count")
        if dimensions_count < 1 or dimensions_count > MAX_DIMENSIONS:
            raise GGUFGroundRefused("GGUF tensor rank is outside the supported range 1..4")
        dims = tuple(cursor.u64("tensor dimension") for _ in range(dimensions_count))
        if any(dim < 1 or dim > (1 << 63) - 1 for dim in dims):
            raise GGUFGroundRefused("GGUF tensor dimensions must be positive signed-63-bit values")
        type_id = cursor.u32("tensor type")
        offset = cursor.u64("tensor data offset")
        type_name, block_elements, block_bytes = GGML_TYPES.get(
            type_id, (f"UNKNOWN_{type_id}", None, None)
        )

        encoded_bytes: int | None = None
        layout_status = "unknown-codec"
        if block_elements is not None and block_bytes is not None:
            if dims[0] % block_elements:
                raise GGUFGroundRefused(
                    f"tensor {name!r} contiguous dimension is not divisible by codec block size"
                )
            rows = math.prod(dims[1:]) if len(dims) > 1 else 1
            row_bytes = (dims[0] // block_elements) * block_bytes
            encoded_bytes = row_bytes * rows
            if encoded_bytes < 0 or encoded_bytes > MAX_U64:
                raise GGUFGroundRefused(f"tensor {name!r} encoded byte size overflows u64")
            layout_status = "known-codec"

        tensors.append(GGUFTensorEntry(
            name=name,
            dimensions=dims,
            type_id=type_id,
            type_name=type_name,
            block_elements=block_elements,
            block_bytes=block_bytes,
            encoded_bytes=encoded_bytes,
            tensor_offset=offset,
            file_offset=0,
            layout_status=layout_status,
        ))

    alignment = selected.get("general.alignment", DEFAULT_ALIGNMENT)
    if type(alignment) is not int or alignment < 1 or alignment > MAX_ALIGNMENT or alignment & (alignment - 1):
        raise GGUFGroundRefused("general.alignment is not a supported positive power of two")
    data_start = _align_up(cursor.position, alignment)
    if data_start > file_size:
        raise GGUFGroundRefused("aligned tensor data begins beyond end of file")
    data_bytes = file_size - data_start

    # Verify known tensor spans. Exact byte aliases are allowed only when their
    # complete layout agrees; partial overlap is never silently accepted.
    ranges: list[tuple[int, int, GGUFTensorEntry]] = []
    completed: list[GGUFTensorEntry] = []
    for tensor in tensors:
        if tensor.tensor_offset % alignment:
            raise GGUFGroundRefused(f"tensor {tensor.name!r} offset is not GGUF-aligned")
        absolute = _checked_add(data_start, tensor.tensor_offset, "tensor absolute file offset")
        if tensor.tensor_offset >= data_bytes:
            raise GGUFGroundRefused(f"tensor {tensor.name!r} begins outside the tensor data blob")
        alias_of = None
        if tensor.encoded_bytes is None:
            status = "unknown-codec"
        else:
            end_relative = _checked_add(tensor.tensor_offset, tensor.encoded_bytes, "tensor data extent")
            if end_relative > data_bytes:
                raise GGUFGroundRefused(f"tensor {tensor.name!r} data extends beyond the file")
            for start, end, previous in ranges:
                if tensor.tensor_offset < end and start < end_relative:
                    if (
                        tensor.tensor_offset == start
                        and end_relative == end
                        and tensor.type_id == previous.type_id
                        and tensor.dimensions == previous.dimensions
                    ):
                        alias_of = previous.name
                        break
                    raise GGUFGroundRefused(
                        f"tensor {tensor.name!r} overlaps {previous.name!r} with a non-identical span"
                    )
            if alias_of is None:
                ranges.append((tensor.tensor_offset, end_relative, tensor))
            status = "exact-alias" if alias_of is not None else "verified"
        completed.append(GGUFTensorEntry(
            name=tensor.name,
            dimensions=tensor.dimensions,
            type_id=tensor.type_id,
            type_name=tensor.type_name,
            block_elements=tensor.block_elements,
            block_bytes=tensor.block_bytes,
            encoded_bytes=tensor.encoded_bytes,
            tensor_offset=tensor.tensor_offset,
            file_offset=absolute,
            layout_status=status,
            alias_of=alias_of,
        ))

    split_count = selected.get("split.count", 1)
    split_index = selected.get("split.no", 0)
    if type(split_count) is not int or split_count < 1:
        raise GGUFGroundRefused("split.count must be a positive integer")
    if type(split_index) is not int or split_index < 0 or split_index >= split_count:
        raise GGUFGroundRefused("split.no must be inside split.count")

    return GGUFRepresentationGround(
        source_content_digest=expected_content_digest,
        source_size_bytes=file_size,
        gguf_version=version,
        byte_order="little" if byte_order == "<" else "big",
        alignment=alignment,
        tensor_data_offset=data_start,
        tensor_data_bytes=data_bytes,
        architecture=selected.get("general.architecture"),
        shard_index=split_index,
        shard_count=split_count,
        selected_metadata=selected,
        metadata_inventory=tuple(entries),
        tensors=tuple(completed),
    )
