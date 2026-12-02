"""Narrow, source-pinned GGML dequantization lenses for Q4_0/Q4_1/Q5_0/Q5_1/Q8_0.

This module decodes one exact 32-element block into IEEE-754 binary32 values.
It is intentionally not a general GGML decoder or a semantic model-weight
proof. Unknown qtypes and big-endian tensor payloads are refused.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct
from typing import Any, Mapping

from .gguf_model_ground import GGUFRepresentationGround
from .packed_gguf_weight_ground import PackedGGUFWeightSnapshot


SCHEMA = "mailcpu.ggml-block-dequantization-lens.v1"
GGML_SOURCE_REPOSITORY = "ggml-org/llama.cpp"
GGML_SOURCE_REVISION = "bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4"
GGML_SOURCE_PATH = "src/ggml-quants.c"
GGML_SOURCE_BLOB_SHA = "40ffe1e6bfda4797708607684c0de332aec3e06e"
GGML_TYPE_SOURCE_PATH = "include/ggml.h"

CODECS = {
    2: {"name": "Q4_0", "block_elements": 32, "block_bytes": 18, "decoder": "q4_0-f16-scale-low-high-nibbles-v1"},
    3: {"name": "Q4_1", "block_elements": 32, "block_bytes": 20, "decoder": "q4_1-f16-scale-min-low-high-nibbles-v1"},
    6: {"name": "Q5_0", "block_elements": 32, "block_bytes": 22, "decoder": "q5_0-f16-scale-qh-u32-low-high-nibbles-v1"},
    7: {"name": "Q5_1", "block_elements": 32, "block_bytes": 24, "decoder": "q5_1-f16-scale-min-qh-u32-low-high-nibbles-v1"},
    8: {"name": "Q8_0", "block_elements": 32, "block_bytes": 34, "decoder": "q8_0-f16-scale-signed-i8-v1"},
}


class GGMLDequantizationRefused(ValueError):
    """The requested block is outside the explicitly implemented codec lens."""


def _f32(value: float) -> float:
    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise GGMLDequantizationRefused("dequantized value does not fit finite IEEE-754 binary32") from exc
    if not math.isfinite(result):
        raise GGMLDequantizationRefused("dequantized value is not finite IEEE-754 binary32")
    return result


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GGMLDequantizationRefused("dequantization evidence is not canonical JSON") from exc


def _decode_q4_0(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) != 18:
        raise GGMLDequantizationRefused("Q4_0 requires exactly 18 bytes per block")
    scale = struct.unpack_from("<e", raw, 0)[0]
    if not math.isfinite(scale):
        raise GGMLDequantizationRefused("Q4_0 half scale must be finite")
    quant = raw[2:]
    low = [_f32(scale * ((byte & 0x0F) - 8)) for byte in quant]
    high = [_f32(scale * ((byte >> 4) - 8)) for byte in quant]
    # GGML's Q4_0 block stores the first 16 logical elements in low nibbles,
    # followed by the next 16 logical elements in high nibbles.
    return tuple(low + high)


def _decode_q4_1(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) != 20:
        raise GGMLDequantizationRefused("Q4_1 requires exactly 20 bytes per block")
    scale, minimum = struct.unpack_from("<ee", raw, 0)
    if not math.isfinite(scale) or not math.isfinite(minimum):
        raise GGMLDequantizationRefused("Q4_1 half scale and minimum must be finite")
    quant = raw[4:]
    low = [_f32(scale * (byte & 0x0F) + minimum) for byte in quant]
    high = [_f32(scale * (byte >> 4) + minimum) for byte in quant]
    return tuple(low + high)


def _decode_q5_0(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) != 22:
        raise GGMLDequantizationRefused("Q5_0 requires exactly 22 bytes per block")
    scale = struct.unpack_from("<e", raw, 0)[0]
    high_bits = struct.unpack_from("<I", raw, 2)[0]
    if not math.isfinite(scale):
        raise GGMLDequantizationRefused("Q5_0 half scale must be finite")
    quant = raw[6:]
    low: list[float] = []
    high: list[float] = []
    for index, byte in enumerate(quant):
        q0 = (byte & 0x0F) | (((high_bits >> index) & 1) << 4)
        q1 = (byte >> 4) | (((high_bits >> (index + 16)) & 1) << 4)
        low.append(_f32(scale * (q0 - 16)))
        high.append(_f32(scale * (q1 - 16)))
    return tuple(low + high)


def _decode_q5_1(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) != 24:
        raise GGMLDequantizationRefused("Q5_1 requires exactly 24 bytes per block")
    scale, minimum = struct.unpack_from("<ee", raw, 0)
    high_bits = struct.unpack_from("<I", raw, 4)[0]
    if not math.isfinite(scale) or not math.isfinite(minimum):
        raise GGMLDequantizationRefused("Q5_1 half scale and minimum must be finite")
    quant = raw[8:]
    low: list[float] = []
    high: list[float] = []
    for index, byte in enumerate(quant):
        q0 = (byte & 0x0F) | (((high_bits >> index) & 1) << 4)
        q1 = (byte >> 4) | (((high_bits >> (index + 16)) & 1) << 4)
        low.append(_f32(scale * q0 + minimum))
        high.append(_f32(scale * q1 + minimum))
    return tuple(low + high)


def _decode_q8_0(raw: bytes) -> tuple[float, ...]:
    if type(raw) is not bytes or len(raw) != 34:
        raise GGMLDequantizationRefused("Q8_0 requires exactly 34 bytes per block")
    scale = struct.unpack_from("<e", raw, 0)[0]
    if not math.isfinite(scale):
        raise GGMLDequantizationRefused("Q8_0 half scale must be finite")
    quant = struct.unpack_from("<32b", raw, 2)
    return tuple(_f32(scale * value) for value in quant)


def dequantize_ggml_block(type_id: int, raw: bytes) -> tuple[float, ...]:
    """Decode one supported Q4/Q5/Q8 block into exactly 32 rounded binary32 values."""
    if type(type_id) is not int:
        raise GGMLDequantizationRefused("GGML type ID must be an integer")
    decoders = {
        2: _decode_q4_0,
        3: _decode_q4_1,
        6: _decode_q5_0,
        7: _decode_q5_1,
        8: _decode_q8_0,
    }
    decoder = decoders.get(type_id)
    if decoder is None:
        raise GGMLDequantizationRefused(
            f"GGML type {type_id} is not admitted by this Q4/Q5/Q8 lens"
        )
    return decoder(raw)


@dataclass(frozen=True, slots=True)
class DequantizedGGMLBlock:
    type_id: int
    type_name: str
    decoder_id: str
    values_f32: tuple[float, ...]
    raw_sha256: str
    representation_digest: str
    source_content_digest: str
    snapshot_identity: str
    tensor: str
    row: int
    block_in_row: int
    tensor_file_offset: int
    source_revision: str = GGML_SOURCE_REVISION
    source_blob_sha: str = GGML_SOURCE_BLOB_SHA

    def __post_init__(self) -> None:
        spec = CODECS.get(self.type_id)
        if spec is None or spec["name"] != self.type_name or spec["decoder"] != self.decoder_id:
            raise GGMLDequantizationRefused("dequantized block codec identity is inconsistent")
        values = tuple(self.values_f32)
        if len(values) != 32 or any(type(v) is not float or not math.isfinite(v) for v in values):
            raise GGMLDequantizationRefused("dequantized block must contain 32 finite binary32 values")
        for field_name, value in (
            ("raw_sha256", self.raw_sha256),
            ("representation_digest", self.representation_digest),
            ("source_content_digest", self.source_content_digest),
            ("snapshot_identity", self.snapshot_identity),
        ):
            if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise GGMLDequantizationRefused(f"{field_name} must be lowercase SHA-256 hex")
        if type(self.row) is not int or self.row < 0 or type(self.block_in_row) is not int or self.block_in_row < 0:
            raise GGMLDequantizationRefused("dequantized block coordinate is invalid")
        if type(self.tensor_file_offset) is not int or self.tensor_file_offset < 0:
            raise GGMLDequantizationRefused("dequantized block file offset is invalid")
        if self.source_revision != GGML_SOURCE_REVISION or self.source_blob_sha != GGML_SOURCE_BLOB_SHA:
            raise GGMLDequantizationRefused("decoder source revision/blob is not the pinned GGML source")
        object.__setattr__(self, "values_f32", values)

    @property
    def identity(self) -> str:
        payload = {
            "schema": SCHEMA,
            "type_id": self.type_id,
            "type_name": self.type_name,
            "decoder_id": self.decoder_id,
            "values_f32": list(self.values_f32),
            "raw_sha256": self.raw_sha256,
            "representation_digest": self.representation_digest,
            "source_content_digest": self.source_content_digest,
            "snapshot_identity": self.snapshot_identity,
            "tensor": self.tensor,
            "row": self.row,
            "block_in_row": self.block_in_row,
            "tensor_file_offset": self.tensor_file_offset,
            "source_revision": self.source_revision,
            "source_blob_sha": self.source_blob_sha,
        }
        return hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + _canonical(payload)).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "identity": self.identity,
            "type_id": self.type_id,
            "type_name": self.type_name,
            "decoder_id": self.decoder_id,
            "values_f32": list(self.values_f32),
            "raw_sha256": self.raw_sha256,
            "representation_digest": self.representation_digest,
            "source_content_digest": self.source_content_digest,
            "snapshot_identity": self.snapshot_identity,
            "tensor": self.tensor,
            "row": self.row,
            "block_in_row": self.block_in_row,
            "tensor_file_offset": self.tensor_file_offset,
            "decoder_source": {
                "repository": GGML_SOURCE_REPOSITORY,
                "revision": self.source_revision,
                "path": GGML_SOURCE_PATH,
                "blob_sha": self.source_blob_sha,
                "type_path": GGML_TYPE_SOURCE_PATH,
            },
            "claims": {
                "packed_block_decoded": True,
                "full_tensor_decoded": False,
                "parameter_point_equivalence_verified": False,
                "operator_semantics_verified": False,
                "numerical_model_equivalence_verified": False,
                "neural_execution_performed": False,
            },
        }


def dequantize_snapshot_block(
    ground: GGUFRepresentationGround,
    snapshot: PackedGGUFWeightSnapshot,
    store: Any,
    *,
    tensor: str,
    row: int,
    block_in_row: int,
) -> DequantizedGGMLBlock:
    """Decode one block only after its GGUF Ground and MWS-003 snapshot are cross-bound."""
    if not isinstance(ground, GGUFRepresentationGround):
        raise TypeError("ground must be a GGUFRepresentationGround")
    if not isinstance(snapshot, PackedGGUFWeightSnapshot):
        raise TypeError("snapshot must be a PackedGGUFWeightSnapshot")
    if ground.byte_order != "little":
        raise GGMLDequantizationRefused("big-endian GGUF packed-block decoding is not yet implemented")
    if snapshot.space.representation_digest != ground.descriptor_digest:
        raise GGMLDequantizationRefused("packed snapshot belongs to a different GGUF representation")
    if snapshot.space.source_content_digest != ground.source_content_digest:
        raise GGMLDequantizationRefused("packed snapshot belongs to a different GGUF source")

    packed_tensor = snapshot.space.tensor(tensor)
    observed = snapshot.observe_block(
        store,
        tensor,
        row=row,
        block_in_row=block_in_row,
    )
    values = dequantize_ggml_block(packed_tensor.type_id, bytes.fromhex(observed["raw_hex"]))
    codec = CODECS[packed_tensor.type_id]
    return DequantizedGGMLBlock(
        type_id=packed_tensor.type_id,
        type_name=packed_tensor.type_name,
        decoder_id=codec["decoder"],
        values_f32=values,
        raw_sha256=observed["raw_sha256"],
        representation_digest=ground.descriptor_digest,
        source_content_digest=ground.source_content_digest,
        snapshot_identity=snapshot.identity,
        tensor=tensor,
        row=row,
        block_in_row=block_in_row,
        tensor_file_offset=observed["tensor_file_offset"],
    )
