"""Dense-Qwen3 tensor-role mapping over a complete multi-file GGUF set.

This reuses the existing Qwen3 role catalogue. Every mapped tensor resolves
through GGR-001 to the exact source shard; dimensions remain GGML-order
structural evidence, not proof of parameter values or model execution.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from typing import Any

from .gguf_shard_set import GGUFShardSetGround
from .gguf_hf_crosswalk import (
    GGUFHFCrosswalkRefused,
    qwen3_gguf_shard_set_hf_crosswalk,
)
from .hf_model_ground import HFModelGround
from .qwen3_tensor_role_ground import (
    TensorRoleObservation,
    _hfg_binding,
    _role_specs,
)


SCHEMA = "mailcpu.qwen3-shard-set-tensor-role-ground.v1"


class Qwen3ShardSetTensorRoleGroundRefused(ValueError):
    """A complete Qwen3 shard-set cannot satisfy the pinned tensor-role profile."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            _plain(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise Qwen3ShardSetTensorRoleGroundRefused(
            "shard-set tensor-role evidence is not canonical finite JSON"
        ) from exc


@dataclass(frozen=True, slots=True)
class Qwen3ShardSetTensorRoleGround:
    """Immutable HFG-to-GGUF tensor-role map with per-role shard addresses."""

    evidence: Mapping[str, Any]
    identity: str

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, Mapping):
            raise Qwen3ShardSetTensorRoleGroundRefused(
                "tensor-role evidence must be a mapping"
            )
        canonical = _canonical(self.evidence)
        expected = hashlib.sha256(
            SCHEMA.encode("utf-8") + b"\x00" + canonical
        ).hexdigest()
        if (
            type(self.identity) is not str
            or len(self.identity) != 64
            or any(ch not in "0123456789abcdef" for ch in self.identity)
            or self.identity != expected
        ):
            raise Qwen3ShardSetTensorRoleGroundRefused(
                "tensor-role identity does not match its canonical evidence"
            )
        if (
            self.evidence.get("schema") != SCHEMA
            or self.evidence.get("outcome") not in {
                "ROLE_SHAPES_MATCHED", "CONTRADICTED", "PARTIAL"
            }
        ):
            raise Qwen3ShardSetTensorRoleGroundRefused(
                "tensor-role evidence schema or outcome is invalid"
            )
        object.__setattr__(self, "evidence", _freeze(_plain(self.evidence)))

    @classmethod
    def build(
        cls,
        gguf: GGUFShardSetGround,
        hf: HFModelGround,
    ) -> "Qwen3ShardSetTensorRoleGround":
        if not isinstance(gguf, GGUFShardSetGround):
            raise TypeError("gguf must be a GGUFShardSetGround")
        if not isinstance(hf, HFModelGround):
            raise TypeError("hf must be a source-pinned HFModelGround")

        family, config, hf_digest, hf_repository, hf_revision, hf_scope = _hfg_binding(hf)
        if family != "qwen3":
            raise Qwen3ShardSetTensorRoleGroundRefused(
                "tensor-role Ground covers dense Qwen3 only"
            )
        try:
            relation = qwen3_gguf_shard_set_hf_crosswalk(gguf, hf)
        except GGUFHFCrosswalkRefused as exc:
            raise Qwen3ShardSetTensorRoleGroundRefused(
                f"Qwen3 shard-set geometry crosswalk refused: {exc}"
            ) from exc

        by_name = {
            tensor.name: tensor
            for shard in gguf.shards
            for tensor in shard.tensors
        }
        observations: list[dict[str, Any]] = []
        mapped_names: set[str] = set()
        role_specs = _role_specs(config)

        for role, hf_tensor, gguf_tensor, expected, required in role_specs:
            mapped_names.add(gguf_tensor)
            observed = by_name.get(gguf_tensor)
            if observed is None:
                if role == "language_model_head" and config.get("tie_word_embeddings") is True:
                    item = TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "unobservable",
                        "GGUF output tensor is absent and HF declares tied embeddings; storage/runtime tying is not proved by absence",
                    ).to_dict()
                elif required:
                    item = TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "contradiction",
                        "required dense-Qwen3 tensor role is absent from the model-wide shard-set directory",
                    ).to_dict()
                else:
                    item = TensorRoleObservation(
                        role, hf_tensor, gguf_tensor, expected, None,
                        "unobservable",
                        "tensor role is not observed and the HF tie policy is not established",
                    ).to_dict()
                item["source_address"] = None
                item["required"] = required
                observations.append(item)
                continue

            address = gguf.tensor_address(gguf_tensor)
            actual_dimensions = tuple(observed.dimensions)
            if actual_dimensions != expected:
                item = TensorRoleObservation(
                    role, hf_tensor, gguf_tensor, expected, actual_dimensions,
                    "contradiction",
                    "GGUF tensor dimensions do not match the HF role shape under GGML reversed dimension order",
                    observed.type_id, observed.type_name, observed.encoded_bytes,
                    observed.file_offset, None,
                ).to_dict()
            else:
                item = TensorRoleObservation(
                    role, hf_tensor, gguf_tensor, expected, actual_dimensions,
                    "verified",
                    "model-wide tensor name and GGML-order dimensions match the declared Qwen3 HF operator role; packed values are not interpreted",
                    observed.type_id, observed.type_name, observed.encoded_bytes,
                    observed.file_offset, None,
                ).to_dict()
            item["source_address"] = address
            item["required"] = required
            observations.append(item)

        token_tensor = by_name.get("token_embd.weight")
        output_tensor = by_name.get("output.weight")
        token_address = (
            gguf.tensor_address("token_embd.weight")
            if token_tensor is not None else None
        )
        output_address = (
            gguf.tensor_address("output.weight")
            if output_tensor is not None else None
        )
        same_source = (
            token_address is not None
            and output_address is not None
            and token_address["source_content_digest"]
            == output_address["source_content_digest"]
        )
        storage_alias = bool(
            same_source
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
            "hf_tie_word_embeddings": config.get("tie_word_embeddings"),
            "gguf_output_tensor_present": output_tensor is not None,
            "gguf_storage_alias_to_token_embedding": storage_alias,
            "same_source_file": bool(same_source),
            "status": "unobservable",
            "note": (
                "an alias is reported only when both tensors resolve to the same source shard; "
                "storage aliasing does not establish semantic tying or output behavior"
            ),
        }

        verified = tuple(
            item["role"] for item in observations if item["status"] == "verified"
        )
        contradictions = tuple(
            item["role"] for item in observations if item["status"] == "contradiction"
        )
        unobservable = tuple(
            item["role"] for item in observations if item["status"] == "unobservable"
        )
        required_roles = tuple(
            role for role, _, _, _, required in role_specs if required
        )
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
            "gguf_shard_set_digest": gguf.descriptor_digest,
            "gguf_source_shards": gguf.to_dict()["shards"],
            "hfg002_crosswalk_identity": relation.identity,
            "hf_model_ground_digest": hf_digest,
            "hf_repository": hf_repository,
            "hf_revision": hf_revision,
            "hf_observation_scope": hf_scope,
            "family": "qwen3",
            "role_profile_source": {
                "repository": "ggml-org/llama.cpp",
                "revision": "ee4671584cbb7da8a281e7ee846c61083fb63f58",
                "reused_role_catalogue": "mailcpu.qwen3-tensor-role-ground.v1",
            },
            "roles": observations,
            "verified_roles": list(verified),
            "contradictory_roles": list(contradictions),
            "unobservable_roles": list(unobservable),
            "required_roles": list(required_roles),
            "required_role_shapes_verified": required_verified,
            "unclassified_gguf_tensors": sorted(set(by_name) - mapped_names),
            "tie_policy_evidence": tie_evidence,
            "claims": {
                "tensor_names_and_shapes_mapped": required_verified and not contradictions,
                "every_observed_role_binds_exact_source_shard": True,
                "operator_semantics_verified": False,
                "parameter_values_verified": False,
                "packed_values_dequantized": False,
                "numerical_equivalence_verified": False,
                "tokenizer_semantics_verified": False,
                "neural_execution_performed": False,
            },
        }
        identity = hashlib.sha256(
            SCHEMA.encode("utf-8") + b"\x00" + _canonical(evidence)
        ).hexdigest()
        return cls(evidence, identity)

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self.evidence), "identity": self.identity}
