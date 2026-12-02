"""Qwen3 tensor-role shape Ground.

This layer maps observed GGUF tensor names and GGML-order dimensions to the
expected dense-Qwen3 HF operator-role names/shapes, conditional on an HFG-002
geometry match. It does not decode packed values, prove the tensors contain
the referenced HF parameters, or establish numerical/functional equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping

from .gguf_model_ground import GGUFRepresentationGround
from .gguf_hf_crosswalk import (
    GGUFHFCrosswalkRefused,
    Qwen3GGUFHFCrosswalk,
    _hfg_binding,
    qwen3_gguf_hf_crosswalk,
)
from .hf_model_ground import HFModelGround
from .packed_gguf_weight_ground import PackedGGUFWeightSnapshot


SCHEMA = "mailcpu.qwen3-tensor-role-ground.v1"
ROLE_MAP_REPOSITORY = "ggml-org/llama.cpp"
ROLE_MAP_REVISION = "ee4671584cbb7da8a281e7ee846c61083fb63f58"
ROLE_MAP_CONVERTER_PATH = "convert_hf_to_gguf.py"
ROLE_MAP_CONVERTER_BLOB_SHA = "11fa4a353cd8eedd92156f487ed409c06b5810e6"
ROLE_MAP_CONSTANTS_PATH = "gguf-py/gguf/constants.py"
MAX_U63 = (1 << 63) - 1
ROLE_MAP_CONSTANTS_BLOB_SHA = "d2b4c86b28152347ab4695e16d15a48a8c97e562"


class Qwen3TensorRoleGroundRefused(ValueError):
    """Observed tensor directory cannot be compared against the pinned Qwen3 role profile."""


@dataclass(frozen=True, slots=True)
class TensorRoleObservation:
    role: str
    hf_tensor: str
    gguf_tensor: str
    expected_dimensions_ggml_order: tuple[int, ...]
    observed_dimensions_ggml_order: tuple[int, ...] | None
    status: str
    note: str
    type_id: int | None = None
    type_name: str | None = None
    encoded_bytes: int | None = None
    tensor_file_offset: int | None = None
    packed_object_digest: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"verified", "contradiction", "unobservable"}:
            raise Qwen3TensorRoleGroundRefused("tensor role status is invalid")
        if not self.role or not self.hf_tensor or not self.gguf_tensor:
            raise Qwen3TensorRoleGroundRefused("tensor role identity is incomplete")
        expected = tuple(self.expected_dimensions_ggml_order)
        observed = (
            tuple(self.observed_dimensions_ggml_order)
            if self.observed_dimensions_ggml_order is not None else None
        )
        if any(type(x) is not int or x <= 0 for x in expected):
            raise Qwen3TensorRoleGroundRefused("expected tensor dimensions are invalid")
        if observed is not None and any(type(x) is not int or x <= 0 for x in observed):
            raise Qwen3TensorRoleGroundRefused("observed tensor dimensions are invalid")
        object.__setattr__(self, "expected_dimensions_ggml_order", expected)
        object.__setattr__(self, "observed_dimensions_ggml_order", observed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "hf_tensor": self.hf_tensor,
            "gguf_tensor": self.gguf_tensor,
            "expected_dimensions_ggml_order": list(self.expected_dimensions_ggml_order),
            "observed_dimensions_ggml_order": (
                list(self.observed_dimensions_ggml_order)
                if self.observed_dimensions_ggml_order is not None else None
            ),
            "status": self.status,
            "note": self.note,
            "type_id": self.type_id,
            "type_name": self.type_name,
            "encoded_bytes": self.encoded_bytes,
            "tensor_file_offset": self.tensor_file_offset,
            "packed_object_digest": self.packed_object_digest,
        }


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            _plain(value), sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise Qwen3TensorRoleGroundRefused("role Ground is not canonical finite JSON") from exc


def _positive_int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if type(value) is not int or not 1 <= value <= MAX_U63:
        raise Qwen3TensorRoleGroundRefused(
            f"HF configuration {key!r} must be a positive signed-63-bit integer"
        )
    return value


def _checked_product(a: int, b: int, label: str) -> int:
    if type(a) is not int or type(b) is not int or a < 0 or b < 0:
        raise Qwen3TensorRoleGroundRefused(f"{label} has invalid dimensions")
    if a and b > MAX_U63 // a:
        raise Qwen3TensorRoleGroundRefused(f"{label} exceeds the signed-63-bit dimension limit")
    return a * b


def _role_specs(config: Mapping[str, Any]) -> tuple[tuple[str, str, str, tuple[int, ...], bool], ...]:
    hidden = _positive_int(config, "hidden_size")
    vocab = _positive_int(config, "vocab_size")
    layers = _positive_int(config, "num_hidden_layers")
    heads = _positive_int(config, "num_attention_heads")
    kv_heads = _positive_int(config, "num_key_value_heads")
    head_dim = _positive_int(config, "head_dim")
    intermediate = _positive_int(config, "intermediate_size")
    query_width = _checked_product(heads, head_dim, "Qwen3 query projection width")
    key_value_width = _checked_product(kv_heads, head_dim, "Qwen3 key/value projection width")
    _checked_product(hidden, vocab, "Qwen3 embedding matrix size")
    _checked_product(hidden, intermediate, "Qwen3 MLP matrix size")

    roles: list[tuple[str, str, str, tuple[int, ...], bool]] = [
        ("token_embedding", "model.embed_tokens.weight", "token_embd.weight", (hidden, vocab), True),
        ("final_norm", "model.norm.weight", "output_norm.weight", (hidden,), True),
    ]
    for layer in range(layers):
        gguf_prefix = f"blk.{layer}."
        hf_prefix = f"model.layers.{layer}."
        roles.extend([
            ("input_norm", hf_prefix + "input_layernorm.weight", gguf_prefix + "attn_norm.weight", (hidden,), True),
            ("query_projection", hf_prefix + "self_attn.q_proj.weight", gguf_prefix + "attn_q.weight", (hidden, query_width), True),
            ("key_projection", hf_prefix + "self_attn.k_proj.weight", gguf_prefix + "attn_k.weight", (hidden, key_value_width), True),
            ("value_projection", hf_prefix + "self_attn.v_proj.weight", gguf_prefix + "attn_v.weight", (hidden, kv_heads * head_dim), True),
            ("attention_output_projection", hf_prefix + "self_attn.o_proj.weight", gguf_prefix + "attn_output.weight", (query_width, hidden), True),
            ("query_norm", hf_prefix + "self_attn.q_norm.weight", gguf_prefix + "attn_q_norm.weight", (head_dim,), True),
            ("key_norm", hf_prefix + "self_attn.k_norm.weight", gguf_prefix + "attn_k_norm.weight", (head_dim,), True),
            ("post_attention_norm", hf_prefix + "post_attention_layernorm.weight", gguf_prefix + "ffn_norm.weight", (hidden,), True),
            ("mlp_gate_projection", hf_prefix + "mlp.gate_proj.weight", gguf_prefix + "ffn_gate.weight", (hidden, intermediate), True),
            ("mlp_up_projection", hf_prefix + "mlp.up_proj.weight", gguf_prefix + "ffn_up.weight", (hidden, intermediate), True),
            ("mlp_down_projection", hf_prefix + "mlp.down_proj.weight", gguf_prefix + "ffn_down.weight", (intermediate, hidden), True),
        ])
    # lm_head is conditional on the HF tie policy and is handled separately.
    if config.get("tie_word_embeddings") is False:
        roles.append(("language_model_head", "lm_head.weight", "output.weight", (hidden, vocab), True))
    elif config.get("tie_word_embeddings") is True:
        roles.append(("language_model_head", "lm_head.weight", "output.weight", (hidden, vocab), False))
    else:
        roles.append(("language_model_head", "lm_head.weight", "output.weight", (hidden, vocab), False))
    return tuple(roles)


@dataclass(frozen=True, slots=True)
class Qwen3TensorRoleGround:
    evidence: Mapping[str, Any]
    identity: str

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, Mapping):
            raise Qwen3TensorRoleGroundRefused("role Ground evidence must be a mapping")
        canonical = _canonical(self.evidence)
        expected = hashlib.sha256(SCHEMA.encode("utf-8") + b"\\x00" + canonical).hexdigest()
        if (
            type(self.identity) is not str
            or len(self.identity) != 64
            or any(character not in "0123456789abcdef" for character in self.identity)
            or self.identity != expected
        ):
            raise Qwen3TensorRoleGroundRefused("role Ground identity does not match its canonical evidence")
        object.__setattr__(self, "evidence", _freeze(_plain(self.evidence)))

    @classmethod
    def build(
        cls,
        gguf: GGUFRepresentationGround,
        hf: HFModelGround,
        *,
        packed_snapshot: PackedGGUFWeightSnapshot | None = None,
    ) -> "Qwen3TensorRoleGround":
        if not isinstance(gguf, GGUFRepresentationGround):
            raise TypeError("gguf must be a GGUFRepresentationGround")
        if not isinstance(hf, HFModelGround):
            raise TypeError("hf must be a source-pinned HFModelGround")
        relation = qwen3_gguf_hf_crosswalk(gguf, hf)
        if relation.outcome != "GEOMETRY_MATCHED":
            raise Qwen3TensorRoleGroundRefused(
                f"Qwen3 tensor-role mapping requires HFG-002 GEOMETRY_MATCHED; got {relation.outcome}"
            )
        family, config, hf_digest, hf_repo, hf_revision, hf_scope = _hfg_binding(hf)
        if family != "qwen3":
            raise Qwen3TensorRoleGroundRefused("tensor-role Ground covers dense Qwen3 only")
        if packed_snapshot is not None:
            if not isinstance(packed_snapshot, PackedGGUFWeightSnapshot):
                raise TypeError("packed_snapshot must be an E-CPU PackedGGUFWeightSnapshot")
            if packed_snapshot.space.representation_digest != gguf.descriptor_digest:
                raise Qwen3TensorRoleGroundRefused("packed snapshot belongs to a different GGUF representation")
            if packed_snapshot.space.source_content_digest != gguf.source_content_digest:
                raise Qwen3TensorRoleGroundRefused("packed snapshot belongs to a different source file")

        by_name = {tensor.name: tensor for tensor in gguf.tensors}
        observations: list[TensorRoleObservation] = []
        mapped_names: set[str] = set()
        role_specs = _role_specs(config)
        packed_by_name = (
            {name: manifest for name, manifest in packed_snapshot.manifests}
            if packed_snapshot is not None else {}
        )
        for role, hf_tensor, gguf_tensor, expected, required in role_specs:
            mapped_names.add(gguf_tensor)
            observed = by_name.get(gguf_tensor)
            if observed is None:
                if role == "language_model_head" and config.get("tie_word_embeddings") is True:
                    observations.append(TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "unobservable",
                        "GGUF output tensor is absent and HF declares tied embeddings; storage/runtime tying is not proved by absence",
                    ))
                elif required:
                    observations.append(TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "contradiction",
                        "required dense-Qwen3 tensor role is absent from the GGUF directory",
                    ))
                else:
                    observations.append(TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "unobservable",
                        "tensor role is not observed and the HF tie policy is not established",
                    ))
                continue

            manifest = packed_by_name.get(gguf_tensor)
            object_digest = getattr(manifest, "content_digest", None) if manifest is not None else None
            if tuple(observed.dimensions) != expected:
                observations.append(TensorRoleObservation(
                    role, hf_tensor, gguf_tensor, expected, tuple(observed.dimensions),
                    "contradiction",
                    "GGUF tensor dimensions do not match the HF role shape under GGML reversed dimension order",
                    observed.type_id, observed.type_name, observed.encoded_bytes,
                    observed.file_offset, object_digest,
                ))
            else:
                observations.append(TensorRoleObservation(
                    role, hf_tensor, gguf_tensor, expected, tuple(observed.dimensions),
                    "verified",
                    "tensor name and GGML-order dimensions match the declared Qwen3 HF operator role; parameter values are not interpreted",
                    observed.type_id, observed.type_name, observed.encoded_bytes,
                    observed.file_offset, object_digest,
                ))

        # Explicitly report tie policy as unobservable at the semantic level.
        tie_value = config.get("tie_word_embeddings")
        token_tensor = by_name.get("token_embd.weight")
        output_tensor = by_name.get("output.weight")
        storage_alias = (
            token_tensor is not None
            and output_tensor is not None
            and (
                output_tensor.alias_of == token_tensor.name
                or (
                    output_tensor.file_offset == token_tensor.file_offset
                    and output_tensor.encoded_bytes == token_tensor.encoded_bytes
                    and output_tensor.type_id == token_tensor.type_id
                    and output_tensor.dimensions == token_tensor.dimensions
                )
            )
        )
        tie_evidence = {
            "hf_tie_word_embeddings": tie_value,
            "gguf_output_tensor_present": output_tensor is not None,
            "gguf_storage_alias_to_token_embedding": bool(storage_alias),
            "status": "unobservable",
            "note": "tensor-directory aliasing is storage evidence only; it does not establish the model's semantic tying policy or output behavior",
        }

        contradictions = tuple(x.role for x in observations if x.status == "contradiction")
        unobservable = tuple(x.role for x in observations if x.status == "unobservable")
        verified = tuple(x.role for x in observations if x.status == "verified")
        required_roles = tuple(role for role, _, _, _, required in role_specs if required)
        required_verified = set(required_roles).issubset(set(verified))
        if contradictions:
            outcome = "CONTRADICTED"
        elif required_verified:
            outcome = "ROLE_SHAPES_MATCHED"
        else:
            outcome = "PARTIAL"

        evidence = {
            "schema": SCHEMA,
            "outcome": outcome,
            "gguf_representation_digest": gguf.descriptor_digest,
            "gguf_source_content_digest": gguf.source_content_digest,
            "hfg002_crosswalk_identity": relation.identity,
            "hf_model_ground_digest": hf_digest,
            "hf_repository": hf_repo,
            "hf_revision": hf_revision,
            "hf_observation_scope": hf_scope,
            "family": "qwen3",
            "role_map_source": {
                "repository": ROLE_MAP_REPOSITORY,
                "revision": ROLE_MAP_REVISION,
                "converter_path": ROLE_MAP_CONVERTER_PATH,
                "converter_blob_sha": ROLE_MAP_CONVERTER_BLOB_SHA,
                "constants_path": ROLE_MAP_CONSTANTS_PATH,
                "constants_blob_sha": ROLE_MAP_CONSTANTS_BLOB_SHA,
            },
            "roles": [item.to_dict() for item in observations],
            "verified_roles": list(verified),
            "contradictory_roles": list(contradictions),
            "unobservable_roles": list(unobservable),
            "required_roles": list(required_roles),
            "required_role_shapes_verified": required_verified,
            "unclassified_gguf_tensors": sorted(set(by_name) - mapped_names),
            "tie_policy_evidence": tie_evidence,
            "packed_snapshot_identity": packed_snapshot.identity if packed_snapshot else None,
            "packed_snapshot_bound": packed_snapshot is not None,
            "claims": {
                "tensor_names_and_shapes_mapped": required_verified and not contradictions,
                "operator_semantics_verified": False,
                "parameter_values_verified": False,
                "packed_values_dequantized": False,
                "numerical_equivalence_verified": False,
                "tokenizer_semantics_verified": False,
                "neural_execution_performed": False,
            },
        }
        canonical = _canonical(evidence)
        identity = hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + canonical).hexdigest()
        return cls(_freeze(evidence), identity)

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self.evidence), "identity": self.identity}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value
