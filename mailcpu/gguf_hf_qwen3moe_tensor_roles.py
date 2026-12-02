"""Source-pinned Qwen3-MoE HFR <-> GGUF tensor-role correspondence.

The crosswalk checks names and shapes against:
- an HFR header-observed Hugging Face tensor inventory;
- an admitted GGUF Representation Ground;
- the pinned llama.cpp Qwen3-MoE conversion and native loader.

It does not hash or compare the HF and GGUF payload values, dequantize packed
blocks, or qualify neural numerics. It establishes structural role/address
correspondence only.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any, Mapping

from .gguf_hf_qwen3moe_crosswalk import Qwen3MoEGGUFHFCrosswalk
from .gguf_model_ground import GGUFRepresentationGround, GGUFTensorEntry
from .hf_model_ground import HFModelGround
from .packed_gguf_weight_ground import PackedGGUFWeightSnapshot


SCHEMA = "mailcpu.gguf-hf-qwen3moe-tensor-role-crosswalk.v1"
LLAMA_CPP_REPOSITORY = "ggml-org/llama.cpp"
LLAMA_CPP_REVISION = "ee4671584cbb7da8a281e7ee846c61083fb63f58"
LLAMA_CPP_SOURCE_BLOBS = MappingProxyType({
    "conversion/base.py": "025dc479085dd8c55a8a6c0647eb5fd2231122d3",
    "conversion/qwen.py": "02e4cb3edc4a040031ad4c339bcb83d8f003700d",
    "gguf-py/gguf/tensor_mapping.py": "3fe84b7d1f338f6e092f698909c2f314316a3720",
    "gguf-py/gguf/constants.py": "d2b4c86b28152347ab4695e16d15a48a8c97e562",
    "src/llama-arch.cpp": "7ce297e19a85b2b48c5004ccf92b582a3d8f376e",
    "src/llama-arch.h": "9e7eb99aaea9e6da9f5cc5a4be9f299b3d2ae907",
    "src/models/qwen3moe.cpp": "53e230477a379a0eef3313c30dd1852c35b52075",
})

# The native Qwen3-MoE loader requests these canonical GGUF names and shapes.
# They are intentionally not inferred from arbitrary suffixes.
_GLOBAL_GGUF_NAMES = MappingProxyType({
    "token_embedding": "token_embd.weight",
    "final_norm": "output_norm.weight",
    "output_head": "output.weight",
})
_LAYER_GGUF_SUFFIXES = MappingProxyType({
    "attention_norm": "attn_norm.weight",
    "query": "attn_q.weight",
    "key": "attn_k.weight",
    "value": "attn_v.weight",
    "query_norm": "attn_q_norm.weight",
    "key_norm": "attn_k_norm.weight",
    "attention_output": "attn_output.weight",
    "feed_forward_norm": "ffn_norm.weight",
    "router": "ffn_gate_inp.weight",
    "expert_gate": "ffn_gate_exps.weight",
    "expert_up": "ffn_up_exps.weight",
    "expert_down": "ffn_down_exps.weight",
})

# This exact conversion path uses separate Q/K/V tensors and separate expert
# gate/up tensors. The converter option fuse_gate_up_exps defaults to False;
# the Qwen3-MoE native loader asks for FFN_GATE_EXPS and FFN_UP_EXPS, not the
# alternative FFN_GATE_UP_EXPS tensor.
CONVERSION_POLICY = MappingProxyType({
    "fuse_qkv": False,
    "fuse_gate_up_exps": False,
    "expert_gate_up_source": "model.layers.{bid}.mlp.experts.gate_up_proj.weight",
    "expert_gate_up_split_axis": 1,
    "expert_gate_up_split_order": ["gate:first-half", "up:second-half"],
    "gguf_dimensions": "reverse-HF-shape-order; no element permutation for direct matrix/vector mappings",
    "per_expert_checkpoint_layout": "not-admitted-by-this-revision",
    "shared_experts": "not-admitted-by-this-revision",
})


class GGUFTensorRoleCrosswalkRefused(ValueError):
    """The observed HFR/GGUF tensor inventories do not satisfy the pinned role map."""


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
        raise GGUFTensorRoleCrosswalkRefused("tensor-role descriptor is not canonical finite JSON") from exc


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


_HFR_DTYPE_BYTES = MappingProxyType({
    "F64": 8, "F32": 4, "BF16": 2, "F16": 2,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
    "F8_E4M3FN": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1, "F8_E8M0": 1,
    "U16": 2, "U32": 4, "U64": 8,
})


def _validate_hfr_inventory(hfg: HFModelGround) -> dict[str, dict[str, Any]]:
    """Recheck the structural invariants of a caller-supplied HFR header inventory."""
    inventory: dict[str, dict[str, Any]] = {}
    ranges: dict[str, list[tuple[int, int]]] = {}
    for entry in hfg.tensor_inventory:
        if not isinstance(entry, (tuple, list)) or len(entry) != 7:
            raise GGUFTensorRoleCrosswalkRefused("HFR tensor inventory record must have seven fields")
        name, dtype, shape, size, shard, offset, header_digest = entry
        if type(name) is not str or not name or name in inventory:
            raise GGUFTensorRoleCrosswalkRefused("HFR tensor names must be unique non-empty text")
        if dtype not in _HFR_DTYPE_BYTES:
            raise GGUFTensorRoleCrosswalkRefused(f"HFR dtype is not admitted by the pinned inventory: {dtype!r}")
        if not isinstance(shape, (tuple, list)) or not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
            raise GGUFTensorRoleCrosswalkRefused(f"HFR tensor shape is invalid for {name}")
        if type(size) is not int or size <= 0 or type(offset) is not int or offset < 0:
            raise GGUFTensorRoleCrosswalkRefused(f"HFR byte extent is invalid for {name}")
        if type(shard) is not str or not shard:
            raise GGUFTensorRoleCrosswalkRefused(f"HFR shard reference is invalid for {name}")
        if (
            type(header_digest) is not str
            or len(header_digest) != 64
            or any(ch not in "0123456789abcdef" for ch in header_digest)
        ):
            raise GGUFTensorRoleCrosswalkRefused(f"HFR header digest is invalid for {name}")
        elements = 1
        for dimension in shape:
            elements *= dimension
        expected_bytes = elements * _HFR_DTYPE_BYTES[dtype]
        if size != expected_bytes or offset > (1 << 64) - 1 - size:
            raise GGUFTensorRoleCrosswalkRefused(f"HFR byte length disagrees with shape/dtype for {name}")
        ranges.setdefault(shard, []).append((offset, offset + size))
        inventory[name] = {
            "name": name,
            "dtype": dtype,
            "shape": tuple(shape),
            "data_bytes": size,
            "shard": shard,
            "data_offset": offset,
            "header_digest": header_digest,
        }
    if not inventory:
        raise GGUFTensorRoleCrosswalkRefused("HFR tensor inventory is empty")
    for shard, spans in ranges.items():
        previous_end = 0
        for start, end in sorted(spans):
            if start < previous_end:
                raise GGUFTensorRoleCrosswalkRefused(f"HFR tensor byte ranges overlap in shard {shard}")
            previous_end = end
    return inventory


def _positive(config: Mapping[str, Any], name: str) -> int:
    value = config.get(name)
    if type(value) is not int or value <= 0:
        raise GGUFTensorRoleCrosswalkRefused(f"HFG {name} must be a positive integer")
    return value


def _gguf_target(name: str, tensor_map: Mapping[str, GGUFTensorEntry]) -> GGUFTensorEntry:
    target = tensor_map.get(name)
    if target is None:
        raise GGUFTensorRoleCrosswalkRefused(f"required GGUF tensor is absent: {name}")
    if target.encoded_bytes is None or target.layout_status not in {"verified", "exact-alias"}:
        raise GGUFTensorRoleCrosswalkRefused(f"GGUF tensor has no verified packed extent: {name}")
    return target


def _shape(actual: tuple[int, ...], expected: tuple[int, ...], label: str) -> None:
    if actual != expected:
        raise GGUFTensorRoleCrosswalkRefused(
            f"{label} shape mismatch: observed {actual}, expected {expected}"
        )


@dataclass(frozen=True, slots=True)
class Qwen3MoEGGUFTensorRoleCrosswalk:
    """One exact source-header to GGUF tensor-role address correspondence."""

    configuration_crosswalk: Qwen3MoEGGUFHFCrosswalk
    role_records: tuple[Mapping[str, Any], ...]
    unmapped_hf_tensor_names: tuple[str, ...]
    unmapped_gguf_tensor_names: tuple[str, ...]
    packed_snapshot: PackedGGUFWeightSnapshot | None = None
    semantic_model_ground_admitted: bool = False
    weight_payload_equivalence_proven: bool = False
    dequantization_performed: bool = False
    numerical_qualification: str = "not-performed"

    def __post_init__(self) -> None:
        if not isinstance(self.configuration_crosswalk, Qwen3MoEGGUFHFCrosswalk):
            raise TypeError("configuration_crosswalk must be a Qwen3MoEGGUFHFCrosswalk")
        if any(type(value) is not bool for value in (
            self.semantic_model_ground_admitted,
            self.weight_payload_equivalence_proven,
            self.dequantization_performed,
        )):
            raise GGUFTensorRoleCrosswalkRefused("tensor-role evidence flags must be explicit booleans")
        if self.semantic_model_ground_admitted or self.weight_payload_equivalence_proven or self.dequantization_performed:
            raise GGUFTensorRoleCrosswalkRefused(
                "structural tensor-role correspondence cannot self-promote semantic or payload proof"
            )
        if self.numerical_qualification != "not-performed":
            raise GGUFTensorRoleCrosswalkRefused("tensor-role correspondence cannot claim numerical qualification")
        packed_manifests: dict[str, Any] = {}
        if self.packed_snapshot is not None:
            if not isinstance(self.packed_snapshot, PackedGGUFWeightSnapshot):
                raise GGUFTensorRoleCrosswalkRefused("packed_snapshot must be a typed MWS-003 snapshot")
            if (
                self.packed_snapshot.space.representation_digest != self.configuration_crosswalk.gguf.descriptor_digest
                or self.packed_snapshot.space.source_content_digest != self.configuration_crosswalk.gguf.source_content_digest
            ):
                raise GGUFTensorRoleCrosswalkRefused("packed snapshot does not bind the same GGUF representation/source identity")
            packed_manifests = dict(self.packed_snapshot.manifests)
        records = tuple(_freeze(dict(record)) for record in self.role_records)
        if not records:
            raise GGUFTensorRoleCrosswalkRefused("tensor-role crosswalk must contain role records")
        roles = [record.get("role") for record in records]
        if any(type(role) is not str or not role for role in roles) or len(set(roles)) != len(roles):
            raise GGUFTensorRoleCrosswalkRefused("tensor role names must be unique non-empty text")
        for record in records:
            required = {"role", "layer", "hfr_source", "gguf_target", "shape_law", "source_slice", "payload_value_equality"}
            extras = set(record) - required
            if extras not in (set(), {"source_segments", "source_segment_order"}):
                raise GGUFTensorRoleCrosswalkRefused("tensor-role record fields are invalid")
            if (
                not required.issubset(record)
                or type(record["payload_value_equality"]) is not str
                or record["payload_value_equality"] not in {
                    "not-compared",
                    "tied-by-HF-configuration-claim-not-byte-verified",
                }
            ):
                raise GGUFTensorRoleCrosswalkRefused("tensor-role record evidence grade is invalid")
            if record["layer"] is not None and (type(record["layer"]) is not int or record["layer"] < 0):
                raise GGUFTensorRoleCrosswalkRefused("tensor-role layer coordinate is invalid")
            if type(record["shape_law"]) is not str or not record["shape_law"]:
                raise GGUFTensorRoleCrosswalkRefused("tensor-role shape law must be non-empty text")

            source = record["hfr_source"]
            target = record["gguf_target"]
            tied_output_fallback = (
                record["role"] == "model.output_head"
                and source is None
                and target is None
                and record["payload_value_equality"] == "tied-by-HF-configuration-claim-not-byte-verified"
            )
            if tied_output_fallback:
                if extras or record["source_slice"] is not None:
                    raise GGUFTensorRoleCrosswalkRefused("tied output fallback cannot carry tensor byte spans")
                continue
            if not isinstance(source, Mapping) or set(source) != {
                "name", "dtype", "shape_hf_order", "data_bytes", "shard",
                "data_offset", "header_digest", "parameter_payload_verified",
            }:
                raise GGUFTensorRoleCrosswalkRefused("HFR tensor source record fields are invalid")
            if not isinstance(target, Mapping) or set(target) != {
                "name", "type_id", "type_name", "shape_ggml_order",
                "encoded_bytes", "file_offset", "layout_status", "alias_of",
                "packed_object_digest",
            }:
                raise GGUFTensorRoleCrosswalkRefused("GGUF tensor target record fields are invalid")
            if (
                type(source["name"]) is not str or not source["name"]
                or type(source["dtype"]) is not str or source["dtype"] not in _HFR_DTYPE_BYTES
                or not isinstance(source["shape_hf_order"], (tuple, list))
                or any(type(dimension) is not int or dimension <= 0 for dimension in source["shape_hf_order"])
                or type(source["data_bytes"]) is not int or source["data_bytes"] <= 0
                or type(source["shard"]) is not str or not source["shard"]
                or type(source["data_offset"]) is not int or source["data_offset"] < 0
                or type(source["header_digest"]) is not str
                or len(source["header_digest"]) != 64
                or any(ch not in "0123456789abcdef" for ch in source["header_digest"])
                or source["parameter_payload_verified"] is not False
            ):
                raise GGUFTensorRoleCrosswalkRefused("HFR tensor source evidence is malformed")
            source_elements = 1
            for dimension in source["shape_hf_order"]:
                source_elements *= dimension
            if source_elements * _HFR_DTYPE_BYTES[source["dtype"]] != source["data_bytes"]:
                raise GGUFTensorRoleCrosswalkRefused("HFR source shape/dtype does not match its byte extent")
            if (
                type(target["name"]) is not str or not target["name"]
                or type(target["type_id"]) is not int or target["type_id"] < 0
                or type(target["type_name"]) is not str or not target["type_name"]
                or not isinstance(target["shape_ggml_order"], (tuple, list))
                or any(type(dimension) is not int or dimension <= 0 for dimension in target["shape_ggml_order"])
                or type(target["encoded_bytes"]) is not int or target["encoded_bytes"] <= 0
                or type(target["file_offset"]) is not int or target["file_offset"] < 0
                or target["layout_status"] not in ("verified", "exact-alias")
                or (target["alias_of"] is not None and (type(target["alias_of"]) is not str or not target["alias_of"]))
                or (target["packed_object_digest"] is not None and (
                    type(target["packed_object_digest"]) is not str
                    or len(target["packed_object_digest"]) != 64
                    or any(ch not in "0123456789abcdef" for ch in target["packed_object_digest"])
                ))
            ):
                raise GGUFTensorRoleCrosswalkRefused("GGUF tensor target evidence is malformed")

            if extras:
                segments = record["source_segments"]
                if (
                    not record["role"].endswith(("expert_gate", "expert_up"))
                    or record["source_slice"] not in ((0, self.configuration_crosswalk.hfg.configuration["moe_intermediate_size"]),
                                                       (self.configuration_crosswalk.hfg.configuration["moe_intermediate_size"],
                                                        2 * self.configuration_crosswalk.hfg.configuration["moe_intermediate_size"]))
                    or record["source_segment_order"] != "ascending-expert-index"
                    or not isinstance(segments, (tuple, list))
                    or not segments
                ):
                    raise GGUFTensorRoleCrosswalkRefused("expert split source segments are invalid")
                configuration = self.configuration_crosswalk.hfg.configuration
                experts = configuration["num_experts"]
                expert_ffn = configuration["moe_intermediate_size"]
                hidden = configuration["hidden_size"]
                source_shape = (experts, 2 * expert_ffn, hidden)
                if tuple(source["shape_hf_order"]) != source_shape:
                    raise GGUFTensorRoleCrosswalkRefused("expert source shape differs from the split contract")
                if tuple(target["shape_ggml_order"]) != (hidden, expert_ffn, experts):
                    raise GGUFTensorRoleCrosswalkRefused("expert target shape differs from the split contract")
                start_axis = record["source_slice"][0]
                expected_byte_length = expert_ffn * hidden * _HFR_DTYPE_BYTES[source["dtype"]]
                if len(segments) != experts:
                    raise GGUFTensorRoleCrosswalkRefused("expert split plan omits one or more experts")
                for expert_index, segment in enumerate(segments):
                    if not isinstance(segment, Mapping) or set(segment) != {
                        "expert_index", "offset_within_hfr_tensor", "shard_data_offset",
                        "byte_length", "logical_coordinates",
                    }:
                        raise GGUFTensorRoleCrosswalkRefused("expert split source segment fields are invalid")
                    expected_offset = (expert_index * 2 * expert_ffn + start_axis) * hidden * _HFR_DTYPE_BYTES[source["dtype"]]
                    expected_coordinates = {
                        "expert": expert_index,
                        "axis_1_start": start_axis,
                        "axis_1_end_exclusive": start_axis + expert_ffn,
                        "hidden_axis": (0, hidden),
                    }
                    if (
                        type(segment["expert_index"]) is not int
                        or segment["expert_index"] != expert_index
                        or type(segment["offset_within_hfr_tensor"]) is not int
                        or segment["offset_within_hfr_tensor"] != expected_offset
                        or type(segment["shard_data_offset"]) is not int
                        or type(segment["byte_length"]) is not int
                        or segment["shard_data_offset"] != source["data_offset"] + expected_offset
                        or segment["byte_length"] != expected_byte_length
                        or not isinstance(segment["logical_coordinates"], Mapping)
                        or dict(segment["logical_coordinates"]) != expected_coordinates
                        or expected_offset > source["data_bytes"] - expected_byte_length
                    ):
                        raise GGUFTensorRoleCrosswalkRefused("expert split source segment geometry is invalid")
            elif record["source_slice"] is not None:
                raise GGUFTensorRoleCrosswalkRefused("only a split expert role may declare a source slice")
            elif record["payload_value_equality"] != "not-compared":
                raise GGUFTensorRoleCrosswalkRefused("only tied output fallback may use a non-default payload evidence grade")
        # Re-bind every record to the two immutable Ground inventories.
        hfg = self.configuration_crosswalk.hfg
        gguf = self.configuration_crosswalk.gguf
        hfr_entries = {
            name: {
                "name": name,
                "dtype": dtype,
                "shape_hf_order": tuple(shape),
                "data_bytes": data_bytes,
                "shard": shard,
                "data_offset": data_offset,
                "header_digest": header_digest,
            }
            for name, dtype, shape, data_bytes, shard, data_offset, header_digest in hfg.tensor_inventory
        }
        gguf_entries = {tensor.name: tensor for tensor in gguf.tensors}
        mapped_hf: set[str] = set()
        mapped_gguf: set[str] = set()
        for record in records:
            source = record["hfr_source"]
            target = record["gguf_target"]
            if source is not None:
                source_name = source["name"]
                expected_source = hfr_entries.get(source_name)
                actual_source = {
                    "name": source["name"],
                    "dtype": source["dtype"],
                    "shape_hf_order": tuple(source["shape_hf_order"]),
                    "data_bytes": source["data_bytes"],
                    "shard": source["shard"],
                    "data_offset": source["data_offset"],
                    "header_digest": source["header_digest"],
                }
                if expected_source != actual_source:
                    raise GGUFTensorRoleCrosswalkRefused("HFR role record differs from the bound HFG inventory")
                mapped_hf.add(source_name)
            if target is not None:
                target_name = target["name"]
                expected_target = gguf_entries.get(target_name)
                if expected_target is None:
                    raise GGUFTensorRoleCrosswalkRefused("GGUF role record refers to a tensor absent from the bound Ground")
                actual_target = {
                    "name": target["name"],
                    "type_id": target["type_id"],
                    "type_name": target["type_name"],
                    "shape_ggml_order": tuple(target["shape_ggml_order"]),
                    "encoded_bytes": target["encoded_bytes"],
                    "file_offset": target["file_offset"],
                    "layout_status": target["layout_status"],
                    "alias_of": target["alias_of"],
                }
                expected_target_record = {
                    "name": expected_target.name,
                    "type_id": expected_target.type_id,
                    "type_name": expected_target.type_name,
                    "shape_ggml_order": tuple(expected_target.dimensions),
                    "encoded_bytes": expected_target.encoded_bytes,
                    "file_offset": expected_target.file_offset,
                    "layout_status": expected_target.layout_status,
                    "alias_of": expected_target.alias_of,
                }
                if actual_target != expected_target_record:
                    raise GGUFTensorRoleCrosswalkRefused("GGUF role record differs from the bound representation Ground")
                expected_packed_digest = (
                    packed_manifests[target_name].content_digest
                    if self.packed_snapshot is not None and target_name in packed_manifests
                    else None
                )
                if target["packed_object_digest"] != expected_packed_digest:
                    raise GGUFTensorRoleCrosswalkRefused("GGUF role record packed-object digest differs from the bound MWS-003 snapshot")
                mapped_gguf.add(target_name)

        config = hfg.configuration
        hidden = _positive(config, "hidden_size")
        vocab = _positive(config, "vocab_size")
        query_width = _positive(config, "num_attention_heads") * _positive(config, "head_dim")
        kv_width = _positive(config, "num_key_value_heads") * _positive(config, "head_dim")
        head_dim = _positive(config, "head_dim")
        experts = _positive(config, "num_experts")
        expert_ffn = _positive(config, "moe_intermediate_size")
        expected_by_role: dict[str, tuple[str, str, tuple[int, ...], tuple[int, ...]]] = {
            "model.token_embedding": (
                "model.embed_tokens.weight", "token_embd.weight",
                (vocab, hidden), (hidden, vocab),
            ),
            "model.final_norm": (
                "model.norm.weight", "output_norm.weight",
                (hidden,), (hidden,),
            ),
            "model.output_head": (
                "lm_head.weight", "output.weight",
                (vocab, hidden), (hidden, vocab),
            ),
        }
        for layer in range(_positive(config, "num_hidden_layers")):
            source_prefix = f"model.layers.{layer}"
            target_prefix = f"blk.{layer}"
            layer_roles = {
                "attention_norm": ("input_layernorm.weight", "attn_norm.weight", (hidden,), (hidden,)),
                "query_projection": ("self_attn.q_proj.weight", "attn_q.weight", (query_width, hidden), (hidden, query_width)),
                "key_projection": ("self_attn.k_proj.weight", "attn_k.weight", (kv_width, hidden), (hidden, kv_width)),
                "value_projection": ("self_attn.v_proj.weight", "attn_v.weight", (kv_width, hidden), (hidden, kv_width)),
                "query_norm": ("self_attn.q_norm.weight", "attn_q_norm.weight", (head_dim,), (head_dim,)),
                "key_norm": ("self_attn.k_norm.weight", "attn_k_norm.weight", (head_dim,), (head_dim,)),
                "attention_output": ("self_attn.o_proj.weight", "attn_output.weight", (hidden, query_width), (query_width, hidden)),
                "feed_forward_norm": ("post_attention_layernorm.weight", "ffn_norm.weight", (hidden,), (hidden,)),
                "router": ("mlp.gate.weight", "ffn_gate_inp.weight", (experts, hidden), (hidden, experts)),
            }
            for role, (source_suffix, target_suffix, source_shape, target_shape) in layer_roles.items():
                expected_by_role[f"layer.{layer}.{role}"] = (
                    f"{source_prefix}.{source_suffix}",
                    f"{target_prefix}.{target_suffix}",
                    source_shape,
                    target_shape,
                )
            for role, target_suffix in (
                ("expert_gate", "ffn_gate_exps.weight"),
                ("expert_up", "ffn_up_exps.weight"),
            ):
                expected_by_role[f"layer.{layer}.{role}"] = (
                    f"{source_prefix}.mlp.experts.gate_up_proj.weight",
                    f"{target_prefix}.{target_suffix}",
                    (experts, 2 * expert_ffn, hidden),
                    (hidden, expert_ffn, experts),
                )
            expected_by_role[f"layer.{layer}.expert_down"] = (
                f"{source_prefix}.mlp.experts.down_proj.weight",
                f"{target_prefix}.ffn_down_exps.weight",
                (experts, hidden, expert_ffn),
                (expert_ffn, hidden, experts),
            )
        expected_roles = set(expected_by_role)
        if set(roles) != expected_roles:
            raise GGUFTensorRoleCrosswalkRefused("tensor-role records do not cover the complete declared Qwen3-MoE role set")
        for record in records:
            role = record["role"]
            if role.startswith("layer."):
                try:
                    named_layer = int(role.split(".", 2)[1])
                except (ValueError, IndexError) as exc:
                    raise GGUFTensorRoleCrosswalkRefused("tensor role has an invalid layer-qualified name") from exc
                if record["layer"] != named_layer:
                    raise GGUFTensorRoleCrosswalkRefused("tensor role layer coordinate differs from its name")
            elif record["layer"] is not None:
                raise GGUFTensorRoleCrosswalkRefused("model-level tensor role cannot carry a layer coordinate")
            if role == "model.output_head" and record["hfr_source"] is None:
                continue
            expected_source, expected_target, expected_source_shape, expected_target_shape = expected_by_role[role]
            source = record["hfr_source"]
            target = record["gguf_target"]
            if (
                source is None
                or target is None
                or source["name"] != expected_source
                or target["name"] != expected_target
                or tuple(source["shape_hf_order"]) != expected_source_shape
                or tuple(target["shape_ggml_order"]) != expected_target_shape
            ):
                raise GGUFTensorRoleCrosswalkRefused(f"tensor role {role!r} does not match its pinned source/target name and shape law")
        if "model.output_head" in roles and next(record for record in records if record["role"] == "model.output_head")["hfr_source"] is None:
            if (
                config.get("tie_word_embeddings") is not True
                or "lm_head.weight" in hfr_entries
                or "output.weight" in gguf_entries
                or "model.embed_tokens.weight" not in hfr_entries
                or "token_embd.weight" not in gguf_entries
            ):
                raise GGUFTensorRoleCrosswalkRefused("tied output fallback does not match the bound source and GGUF inventories")

        hf_names = tuple(self.unmapped_hf_tensor_names)
        gguf_names = tuple(self.unmapped_gguf_tensor_names)
        if (
            any(type(name) is not str or not name for name in hf_names)
            or any(type(name) is not str or not name for name in gguf_names)
        ):
            raise GGUFTensorRoleCrosswalkRefused("unmapped tensor names must be non-empty text")
        if len(set(hf_names)) != len(hf_names) or len(set(gguf_names)) != len(gguf_names):
            raise GGUFTensorRoleCrosswalkRefused("unmapped tensor inventories must be unique")
        if set(hf_names) != set(hfr_entries) - mapped_hf:
            raise GGUFTensorRoleCrosswalkRefused("unmapped HFR inventory does not exactly match unclaimed source tensors")
        if set(gguf_names) != set(gguf_entries) - mapped_gguf:
            raise GGUFTensorRoleCrosswalkRefused("unmapped GGUF inventory does not exactly match unclaimed target tensors")
        if any(type(value) is not bool for value in (
            self.semantic_model_ground_admitted,
            self.weight_payload_equivalence_proven,
            self.dequantization_performed,
        )):
            raise GGUFTensorRoleCrosswalkRefused("tensor-role result flags must be booleans")
        object.__setattr__(self, "role_records", records)
        object.__setattr__(self, "unmapped_hf_tensor_names", tuple(sorted(hf_names)))
        object.__setattr__(self, "unmapped_gguf_tensor_names", tuple(sorted(gguf_names)))
        _canonical(self.to_dict())

    @classmethod
    def from_grounds(
        cls,
        gguf: GGUFRepresentationGround,
        hfg: HFModelGround,
        *,
        configuration_crosswalk: Qwen3MoEGGUFHFCrosswalk | None = None,
        packed_snapshot: PackedGGUFWeightSnapshot | None = None,
    ) -> "Qwen3MoEGGUFTensorRoleCrosswalk":
        if not isinstance(gguf, GGUFRepresentationGround):
            raise TypeError("gguf must be a GGUFRepresentationGround")
        if not isinstance(hfg, HFModelGround):
            raise TypeError("hfg must be an HFModelGround")

        config_map = configuration_crosswalk or Qwen3MoEGGUFHFCrosswalk.from_grounds(gguf, hfg)
        if (
            config_map.gguf.descriptor_digest != gguf.descriptor_digest
            or config_map.hfg.descriptor_digest != hfg.descriptor_digest
        ):
            raise GGUFTensorRoleCrosswalkRefused("configuration crosswalk refers to different Ground identities")
        if packed_snapshot is not None:
            if not isinstance(packed_snapshot, PackedGGUFWeightSnapshot):
                raise TypeError("packed_snapshot must be a PackedGGUFWeightSnapshot")
            if (
                packed_snapshot.space.representation_digest != gguf.descriptor_digest
                or packed_snapshot.space.source_content_digest != gguf.source_content_digest
            ):
                raise GGUFTensorRoleCrosswalkRefused("packed snapshot refers to a different GGUF representation/source")
            packed_manifests = dict(packed_snapshot.manifests)
        else:
            packed_manifests = {}
        if hfg.observation_scope != "hfr_header_observed" or not hfg.tensor_inventory:
            raise GGUFTensorRoleCrosswalkRefused(
                "tensor-role mapping requires HFR header-observed source tensor inventory; config_only is insufficient"
            )
        if not gguf.is_single_file_model or not gguf.tensor_layout_complete:
            raise GGUFTensorRoleCrosswalkRefused(
                "tensor-role mapping requires one complete GGUF with every tensor codec layout known"
            )
        if gguf.byte_order != "little":
            raise GGUFTensorRoleCrosswalkRefused("this pinned Qwen3-MoE tensor-role map admits little-endian GGUF only")

        config = hfg.configuration
        if config.get("model_type") != "qwen3_moe":
            raise GGUFTensorRoleCrosswalkRefused("HFG model family must be qwen3_moe")
        if config.get("attention_bias") is not False:
            raise GGUFTensorRoleCrosswalkRefused("Qwen3-MoE crosswalk currently requires attention_bias=false")
        layer_count = _positive(config, "num_hidden_layers")
        hidden = _positive(config, "hidden_size")
        query_heads = _positive(config, "num_attention_heads")
        kv_heads = _positive(config, "num_key_value_heads")
        head_dim = _positive(config, "head_dim")
        vocab = _positive(config, "vocab_size")
        experts = _positive(config, "num_experts")
        expert_ffn = _positive(config, "moe_intermediate_size")
        if query_heads % kv_heads:
            raise GGUFTensorRoleCrosswalkRefused("query head count must be divisible by KV head count")
        query_width = query_heads * head_dim
        kv_width = kv_heads * head_dim
        for layer in range(layer_count):
            if hfg.layer_kind(layer) != "moe":
                raise GGUFTensorRoleCrosswalkRefused(
                    f"Qwen3-MoE native loader expects a MoE tensor set in every layer; layer {layer} is not MoE"
                )
        if _positive(config, "num_experts_per_tok") > experts:
            raise GGUFTensorRoleCrosswalkRefused("active expert count exceeds total experts")

        hf_map = _validate_hfr_inventory(hfg)
        gguf_map = {tensor.name: tensor for tensor in gguf.tensors}
        used_hf: set[str] = set()
        used_gguf: set[str] = set()
        records: list[dict[str, Any]] = []

        def map_tensor(
            role: str,
            hf_name: str,
            gguf_name: str,
            hf_shape: tuple[int, ...],
            gguf_shape: tuple[int, ...],
            transform: str,
            *,
            source_slice: tuple[int, int] | None = None,
        ) -> None:
            source = hf_map.get(hf_name)
            if source is None:
                raise GGUFTensorRoleCrosswalkRefused(f"required HFR tensor is absent: {hf_name}")
            _shape(source["shape"], hf_shape, f"HFR {hf_name}")
            target = _gguf_target(gguf_name, gguf_map)
            _shape(target.dimensions, gguf_shape, f"GGUF {gguf_name}")
            records.append({
                "role": role,
                "layer": None if not role.startswith("layer.") else int(role.split(".", 2)[1]),
                "hfr_source": {
                    "name": hf_name,
                    "dtype": source["dtype"],
                    "shape_hf_order": list(source["shape"]),
                    "data_bytes": source["data_bytes"],
                    "shard": source["shard"],
                    "data_offset": source["data_offset"],
                    "header_digest": source["header_digest"],
                    "parameter_payload_verified": False,
                },
                "gguf_target": {
                    "name": gguf_name,
                    "type_id": target.type_id,
                    "type_name": target.type_name,
                    "shape_ggml_order": list(target.dimensions),
                    "encoded_bytes": target.encoded_bytes,
                    "file_offset": target.file_offset,
                    "layout_status": target.layout_status,
                    "alias_of": target.alias_of,
                    "packed_object_digest": (
                        packed_manifests[gguf_name].content_digest
                        if gguf_name in packed_manifests else None
                    ),
                },
                "shape_law": transform,
                "source_slice": list(source_slice) if source_slice is not None else None,
                "payload_value_equality": "not-compared",
            })
            used_hf.add(hf_name)
            used_gguf.add(gguf_name)

        map_tensor(
            "model.token_embedding",
            "model.embed_tokens.weight",
            _GLOBAL_GGUF_NAMES["token_embedding"],
            (vocab, hidden),
            (hidden, vocab),
            "reverse-HF-dimensions; preserve contiguous source element order",
        )
        map_tensor(
            "model.final_norm",
            "model.norm.weight",
            _GLOBAL_GGUF_NAMES["final_norm"],
            (hidden,),
            (hidden,),
            "identity-vector-shape",
        )

        tied = config.get("tie_word_embeddings")
        if type(tied) is not bool:
            raise GGUFTensorRoleCrosswalkRefused("HFG tie_word_embeddings must be an explicit boolean")
        if tied:
            hf_output = hf_map.get("lm_head.weight")
            gguf_output = gguf_map.get(_GLOBAL_GGUF_NAMES["output_head"])
            if hf_output is None and gguf_output is None:
                records.append({
                    "role": "model.output_head",
                    "layer": None,
                    "hfr_source": None,
                    "gguf_target": None,
                    "shape_law": "native Qwen3-MoE loader duplicates token_embd when output.weight is absent",
                    "source_slice": None,
                    "payload_value_equality": "tied-by-HF-configuration-claim-not-byte-verified",
                })
            elif hf_output is not None and gguf_output is not None:
                map_tensor(
                    "model.output_head",
                    "lm_head.weight",
                    _GLOBAL_GGUF_NAMES["output_head"],
                    (vocab, hidden),
                    (hidden, vocab),
                    "reverse-HF-dimensions; config declares tied embeddings but bytes are not compared",
                )
            else:
                raise GGUFTensorRoleCrosswalkRefused(
                    "tied output head is present in only one of HFR or GGUF; explicit alias/duplicate relation is unresolved"
                )
        else:
            map_tensor(
                "model.output_head",
                "lm_head.weight",
                _GLOBAL_GGUF_NAMES["output_head"],
                (vocab, hidden),
                (hidden, vocab),
                "reverse-HF-dimensions; preserve contiguous source element order",
            )

        for layer in range(layer_count):
            prefix = f"model.layers.{layer}"
            target_prefix = f"blk.{layer}"
            layer_roles = (
                ("attention_norm", "input_layernorm.weight", "attn_norm.weight",
                 (hidden,), (hidden,), "identity-vector-shape"),
                ("query_projection", "self_attn.q_proj.weight", "attn_q.weight",
                 (query_width, hidden), (hidden, query_width), "reverse-HF-dimensions; preserve contiguous source element order"),
                ("key_projection", "self_attn.k_proj.weight", "attn_k.weight",
                 (kv_width, hidden), (hidden, kv_width), "reverse-HF-dimensions; preserve contiguous source element order"),
                ("value_projection", "self_attn.v_proj.weight", "attn_v.weight",
                 (kv_width, hidden), (hidden, kv_width), "reverse-HF-dimensions; preserve contiguous source element order"),
                ("query_norm", "self_attn.q_norm.weight", "attn_q_norm.weight",
                 (head_dim,), (head_dim,), "identity-vector-shape"),
                ("key_norm", "self_attn.k_norm.weight", "attn_k_norm.weight",
                 (head_dim,), (head_dim,), "identity-vector-shape"),
                ("attention_output", "self_attn.o_proj.weight", "attn_output.weight",
                 (hidden, query_width), (query_width, hidden), "reverse-HF-dimensions; preserve contiguous source element order"),
                ("feed_forward_norm", "post_attention_layernorm.weight", "ffn_norm.weight",
                 (hidden,), (hidden,), "identity-vector-shape"),
                ("router", "mlp.gate.weight", "ffn_gate_inp.weight",
                 (experts, hidden), (hidden, experts), "reverse-HF-dimensions; preserve contiguous source element order"),
            )
            for role, hf_suffix, gguf_suffix, hf_shape, gguf_shape, law in layer_roles:
                map_tensor(
                    f"layer.{layer}.{role}",
                    f"{prefix}.{hf_suffix}",
                    f"{target_prefix}.{gguf_suffix}",
                    hf_shape,
                    gguf_shape,
                    law,
                )

            gate_up_source = f"{prefix}.mlp.experts.gate_up_proj.weight"
            gate_up = hf_map.get(gate_up_source)
            if gate_up is None:
                raise GGUFTensorRoleCrosswalkRefused(
                    f"required aggregated HFR gate_up_proj tensor is absent: {gate_up_source}; per-expert checkpoint layout is not admitted"
                )
            expected_gate_up = (experts, 2 * expert_ffn, hidden)
            _shape(gate_up["shape"], expected_gate_up, f"HFR {gate_up_source}")
            source_elements = experts * 2 * expert_ffn * hidden
            if type(gate_up["data_bytes"]) is not int or gate_up["data_bytes"] <= 0 or gate_up["data_bytes"] % source_elements:
                raise GGUFTensorRoleCrosswalkRefused("aggregated gate_up_proj byte length does not divide its declared shape")
            source_element_bytes = gate_up["data_bytes"] // source_elements
            for which, target_suffix, interval in (
                ("gate", "ffn_gate_exps.weight", (0, expert_ffn)),
                ("up", "ffn_up_exps.weight", (expert_ffn, 2 * expert_ffn)),
            ):
                target_name = f"{target_prefix}.{target_suffix}"
                target = _gguf_target(target_name, gguf_map)
                _shape(target.dimensions, (hidden, expert_ffn, experts), f"GGUF {target_name}")
                source_segments = []
                for expert_index in range(experts):
                    element_offset = (expert_index * (2 * expert_ffn) + interval[0]) * hidden
                    byte_offset = element_offset * source_element_bytes
                    byte_length = expert_ffn * hidden * source_element_bytes
                    source_segments.append({
                        "expert_index": expert_index,
                        "offset_within_hfr_tensor": byte_offset,
                        "shard_data_offset": gate_up["data_offset"] + byte_offset,
                        "byte_length": byte_length,
                        "logical_coordinates": {
                            "expert": expert_index,
                            "axis_1_start": interval[0],
                            "axis_1_end_exclusive": interval[1],
                            "hidden_axis": [0, hidden],
                        },
                    })
                records.append({
                    "role": f"layer.{layer}.expert_{which}",
                    "layer": layer,
                    "hfr_source": {
                        "name": gate_up_source,
                        "dtype": gate_up["dtype"],
                        "shape_hf_order": list(gate_up["shape"]),
                        "data_bytes": gate_up["data_bytes"],
                        "shard": gate_up["shard"],
                        "data_offset": gate_up["data_offset"],
                        "header_digest": gate_up["header_digest"],
                        "parameter_payload_verified": False,
                    },
                    "gguf_target": {
                        "name": target_name,
                        "type_id": target.type_id,
                        "type_name": target.type_name,
                        "shape_ggml_order": list(target.dimensions),
                        "encoded_bytes": target.encoded_bytes,
                        "file_offset": target.file_offset,
                        "layout_status": target.layout_status,
                        "alias_of": target.alias_of,
                        "packed_object_digest": (
                            packed_manifests[target_name].content_digest
                            if target_name in packed_manifests else None
                        ),
                    },
                    "shape_law": "for each expert, slice axis 1, concatenate expert slices in ascending ID, then reverse dimensions; preserve each slice's contiguous element order",
                    "source_slice": list(interval),
                    "source_segments": source_segments,
                    "source_segment_order": "ascending-expert-index",
                    "payload_value_equality": "not-compared",
                })
                used_gguf.add(target_name)
            used_hf.add(gate_up_source)

            down_source = f"{prefix}.mlp.experts.down_proj.weight"
            map_tensor(
                f"layer.{layer}.expert_down",
                down_source,
                f"{target_prefix}.ffn_down_exps.weight",
                (experts, hidden, expert_ffn),
                (expert_ffn, hidden, experts),
                "reverse-HF-dimensions; preserve contiguous source element order",
            )

        hf_names = set(hf_map)
        gguf_names = set(gguf_map)
        unmapped_hf = tuple(sorted(hf_names - used_hf))
        unmapped_gguf = tuple(sorted(gguf_names - used_gguf))
        return cls(
            configuration_crosswalk=config_map,
            role_records=tuple(records),
            unmapped_hf_tensor_names=unmapped_hf,
            unmapped_gguf_tensor_names=unmapped_gguf,
            packed_snapshot=packed_snapshot,
        )

    @property
    def tensor_roles_admitted(self) -> bool:
        return not self.unmapped_hf_tensor_names and not self.unmapped_gguf_tensor_names

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            SCHEMA.encode("utf-8") + b"\x00" + _canonical(self.to_dict())
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "configuration_crosswalk_identity": self.configuration_crosswalk.identity,
            "gguf_representation_digest": self.configuration_crosswalk.gguf.descriptor_digest,
            "packed_snapshot_identity": self.packed_snapshot.identity if self.packed_snapshot is not None else None,
            "hfg_descriptor_digest": self.configuration_crosswalk.hfg.descriptor_digest,
            "llama_cpp_sources": {
                "repository": LLAMA_CPP_REPOSITORY,
                "revision": LLAMA_CPP_REVISION,
                "source_blobs": dict(LLAMA_CPP_SOURCE_BLOBS),
                "conversion_policy": _plain(CONVERSION_POLICY),
            },
            "role_records": [_plain(record) for record in self.role_records],
            "unmapped_hf_tensor_names": list(self.unmapped_hf_tensor_names),
            "unmapped_gguf_tensor_names": list(self.unmapped_gguf_tensor_names),
            "evidence_status": {
                "tensor_role_crosswalk": "complete" if self.tensor_roles_admitted else "partial",
                "tensor_roles_admitted": self.tensor_roles_admitted,
                "semantic_model_ground_admitted": False,
                "hfr_parameter_payloads_verified": False,
                "gguf_parameter_payloads_compared_to_hfr": False,
                "packed_snapshot_bound": self.packed_snapshot is not None,
                "dequantization_performed": False,
                "tokenizer_semantics_admitted": False,
                "numerical_qualification": "not-performed",
                "neural_execution_performed": False,
            },
        }
