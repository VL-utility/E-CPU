"""Qwen3 GGUF ↔ HF Model Ground structural crosswalk.

This translator compares an already-admitted GGUF representation against the
existing, source-pinned E-CPU HFModelGround. It never constructs an HF Ground
from a GGUF architecture string. The result is a field-level evidence relation,
not a proof of operator semantics, weight equivalence or inference correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping

from .gguf_model_ground import GGUFRepresentationGround
from .hf_model_ground import HFModelGround


SCHEMA = "mailcpu.gguf-hf-qwen3-crosswalk.v1"
REQUIRED_GEOMETRY = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim/key_length",
    "head_dim/value_length",
    "intermediate_size",
    "max_position_embeddings",
    "rms_norm_eps",
)


class GGUFHFCrosswalkRefused(ValueError):
    """The supplied Grounds cannot be compared under the declared Qwen3 crosswalk."""


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({key: _freeze_value(item) for key, item in value.items()})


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
        raise GGUFHFCrosswalkRefused("crosswalk evidence is not canonical finite JSON") from exc


@dataclass(frozen=True, slots=True)
class FieldRelation:
    field: str
    hf_path: str | None
    gguf_key: str | None
    hf_value: Any
    gguf_value: Any
    status: str
    comparison: str
    note: str

    def __post_init__(self) -> None:
        if self.status not in {"verified", "contradiction", "unobservable"}:
            raise GGUFHFCrosswalkRefused("field relation status is invalid")
        if self.comparison not in {"exact", "float32-tolerance", "count-only", "none"}:
            raise GGUFHFCrosswalkRefused("field relation comparison is invalid")
        if type(self.field) is not str or not self.field:
            raise GGUFHFCrosswalkRefused("field relation name is invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "hf_path": self.hf_path,
            "gguf_key": self.gguf_key,
            "hf_value": _plain(self.hf_value),
            "gguf_value": _plain(self.gguf_value),
            "status": self.status,
            "comparison": self.comparison,
            "note": self.note,
        }


def _hfg_binding(hf: HFModelGround) -> tuple[str, Mapping[str, Any], str, str, str, str]:
    """Read the public typed HFG descriptor, retaining its source provenance."""
    to_dict = getattr(hf, "to_dict", None)
    payload = to_dict() if callable(to_dict) else {}
    if not isinstance(payload, Mapping):
        raise GGUFHFCrosswalkRefused("HFModelGround.to_dict() must return a mapping")

    def value(names: tuple[str, ...], payload_names: tuple[str, ...] | None = None) -> Any:
        for name in names:
            candidate = getattr(hf, name, None)
            if candidate is not None:
                return candidate
        for name in payload_names or names:
            candidate = payload.get(name)
            if candidate is not None:
                return candidate
        return None

    configuration = value(("configuration", "config"))
    if not isinstance(configuration, Mapping):
        raise GGUFHFCrosswalkRefused("HFModelGround must expose a normalized configuration mapping")
    family = value(("family", "model_family"))
    if family is None:
        family = configuration.get("model_type")
    repository = value(("repository", "repo_id"))
    revision = value(("revision", "commit_sha", "pinned_revision"))
    observation_scope = value(("observation_scope", "evidence_scope", "scope"))
    if type(repository) is not str or not repository or type(revision) is not str or not revision:
        raise GGUFHFCrosswalkRefused("HFModelGround repository/revision provenance is incomplete")
    if type(family) is not str or not family:
        raise GGUFHFCrosswalkRefused("HFModelGround family is not explicit")

    digest = value(("descriptor_digest", "digest"))
    identity_basis = "HFG-descriptor-digest"
    if digest is None:
        # Some HFG revisions expose only the immutable typed serialization.
        # Bind that record under a local domain instead of inventing an upstream digest.
        digest = hashlib.sha256(
            b"mailcpu.hfg-record-binding.v1\x00" + _canonical(payload)
        ).hexdigest()
        identity_basis = "canonical-HFG-to-dict-record"
    if (
        type(digest) is not str or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise GGUFHFCrosswalkRefused("HFModelGround descriptor identity is invalid")
    return family, configuration, digest, repository, revision, str(observation_scope or "unspecified")


def _relation(
    *,
    field_name: str,
    hf_path: str | None,
    gguf_key: str | None,
    hf_value: Any,
    gguf_value: Any,
    comparison: str,
    note: str,
    tolerance: float = 1e-6,
) -> FieldRelation:
    if hf_value is None or gguf_value is None:
        return FieldRelation(
            field_name, hf_path, gguf_key, hf_value, gguf_value,
            "unobservable", "none",
            "one or both representations do not expose this field",
        )
    if comparison == "exact":
        matches = type(hf_value) is type(gguf_value) and hf_value == gguf_value
    elif comparison == "float32-tolerance":
        if (
            type(hf_value) not in (int, float)
            or type(gguf_value) not in (int, float)
            or not math.isfinite(float(hf_value))
            or not math.isfinite(float(gguf_value))
        ):
            matches = False
        else:
            matches = math.isclose(
                float(hf_value), float(gguf_value), rel_tol=tolerance, abs_tol=0.0
            )
    elif comparison == "count-only":
        matches = type(hf_value) is int and type(gguf_value) is int and hf_value == gguf_value
    else:
        raise GGUFHFCrosswalkRefused(f"unsupported comparison rule {comparison!r}")
    return FieldRelation(
        field_name, hf_path, gguf_key, hf_value, gguf_value,
        "verified" if matches else "contradiction",
        comparison,
        note if matches else f"observed values contradict: HF={hf_value!r}, GGUF={gguf_value!r}",
    )


def qwen3_gguf_hf_crosswalk(
    gguf: GGUFRepresentationGround,
    hf: HFModelGround,
) -> "Qwen3GGUFHFCrosswalk":
    """Compare a single-file Qwen3 GGUF descriptor with a pinned HF Model Ground."""
    if not isinstance(gguf, GGUFRepresentationGround):
        raise TypeError("gguf must be a GGUFRepresentationGround")
    if not isinstance(hf, HFModelGround):
        raise TypeError("hf must be a source-pinned HFModelGround")
    (
        hf_family,
        config,
        hf_descriptor_digest,
        hf_repository,
        hf_revision,
        hf_observation_scope,
    ) = _hfg_binding(hf)
    if hf_family != "qwen3":
        raise GGUFHFCrosswalkRefused("crosswalk currently covers dense Qwen3 HF Grounds only")
    if gguf.architecture != "qwen3":
        raise GGUFHFCrosswalkRefused("GGUF general.architecture must be exactly 'qwen3'")
    if not gguf.is_single_file_model:
        raise GGUFHFCrosswalkRefused("Qwen3 GGUF-HFG crosswalk requires a complete single-file representation")
    if not gguf.tensor_layout_complete:
        raise GGUFHFCrosswalkRefused("Qwen3 GGUF representation has unknown/retired tensor codecs")

    metadata = gguf.selected_metadata
    prefix = "qwen3."
    relations: list[FieldRelation] = []

    exact_mappings = (
        ("num_hidden_layers", "block_count"),
        ("hidden_size", "embedding_length"),
        ("num_attention_heads", "attention.head_count"),
        ("num_key_value_heads", "attention.head_count_kv"),
        ("intermediate_size", "feed_forward_length"),
        ("max_position_embeddings", "context_length"),
    )
    for hf_field, suffix in exact_mappings:
        gguf_key = prefix + suffix
        relations.append(_relation(
            field_name=hf_field,
            hf_path=f"configuration.{hf_field}",
            gguf_key=gguf_key,
            hf_value=config.get(hf_field),
            gguf_value=metadata.get(gguf_key),
            comparison="exact",
            note=f"HF {hf_field} exactly matches GGUF {suffix}",
        ))

    # HF head_dim is explicit. GGUF exposes key and value widths independently;
    # each must equal HF head_dim, not merely equal each other.
    hf_head_dim = config.get("head_dim")
    for suffix in ("attention.key_length", "attention.value_length"):
        gguf_key = prefix + suffix
        relations.append(_relation(
            field_name="head_dim/" + suffix.rsplit(".", 1)[-1],
            hf_path="configuration.head_dim",
            gguf_key=gguf_key,
            hf_value=hf_head_dim,
            gguf_value=metadata.get(gguf_key),
            comparison="exact",
            note=f"HF head_dim matches GGUF {suffix}",
        ))

    relations.append(_relation(
        field_name="rms_norm_eps",
        hf_path="configuration.rms_norm_eps",
        gguf_key=prefix + "attention.layer_norm_rms_epsilon",
        hf_value=config.get("rms_norm_eps"),
        gguf_value=metadata.get(prefix + "attention.layer_norm_rms_epsilon"),
        comparison="float32-tolerance",
        note="RMS epsilon agrees within 1e-6 relative tolerance",
    ))

    tokenizer_tokens = metadata.get("tokenizer.ggml.tokens")
    token_count = (
        tokenizer_tokens.get("count")
        if isinstance(tokenizer_tokens, Mapping)
        else None
    )
    relations.append(_relation(
        field_name="vocab_size",
        hf_path="configuration.vocab_size",
        gguf_key="tokenizer.ggml.tokens",
        hf_value=config.get("vocab_size"),
        gguf_value=token_count,
        comparison="count-only",
        note="only vocabulary entry count is compared; token bytes and token-ID semantics are not verified",
    ))

    rope_key = prefix + "rope.freq_base"
    relations.append(_relation(
        field_name="rope_theta",
        hf_path="configuration.rope_theta",
        gguf_key=rope_key,
        hf_value=config.get("rope_theta"),
        gguf_value=metadata.get(rope_key),
        comparison="float32-tolerance",
        note="RoPE base agrees within 1e-6 relative tolerance",
    ))

    # GGUF's generic file directory does not prove the HF tie policy.
    relations.append(FieldRelation(
        "tie_word_embeddings",
        "configuration.tie_word_embeddings",
        None,
        config.get("tie_word_embeddings"),
        None,
        "unobservable",
        "none",
        "GGUF representation directory does not establish the semantic embedding/output tie policy",
    ))

    verified = tuple(r.field for r in relations if r.status == "verified")
    contradictions = tuple(r.field for r in relations if r.status == "contradiction")
    unobservable = tuple(r.field for r in relations if r.status == "unobservable")
    required = set(REQUIRED_GEOMETRY)
    required_verified = required.issubset(set(verified))
    if contradictions:
        outcome = "CONTRADICTED"
    elif required_verified:
        outcome = "GEOMETRY_MATCHED"
    else:
        outcome = "PARTIAL"

    evidence = {
        "schema": SCHEMA,
        "gguf_representation_digest": gguf.descriptor_digest,
        "gguf_source_content_digest": gguf.source_content_digest,
        "hf_model_ground_digest": hf_descriptor_digest,
        "hf_repository": hf_repository,
        "hf_revision": hf_revision,
        "hf_observation_scope": hf_observation_scope,
        "hf_identity_basis": "HFG-descriptor-digest" if getattr(hf, "descriptor_digest", None) is not None or getattr(hf, "digest", None) is not None else "canonical-HFG-to-dict-record",
        "family": "qwen3",
        "relations": [relation.to_dict() for relation in relations],
        "verified_fields": list(verified),
        "contradictions": list(contradictions),
        "unobservable_fields": list(unobservable),
        "required_geometry_fields": list(REQUIRED_GEOMETRY),
        "required_geometry_verified": required_verified,
        "outcome": outcome,
        "claims": {
            "semantic_model_ground_admitted": False,
            "operator_roles_verified": False,
            "weights_dequantized": False,
            "numerical_equivalence_verified": False,
            "tokenizer_semantics_verified": False,
            "neural_execution_performed": False,
        },
    }
    return Qwen3GGUFHFCrosswalk(evidence)


@dataclass(frozen=True, slots=True)
class Qwen3GGUFHFCrosswalk:
    """Immutable field-by-field relation between GGUF representation and HF HFG."""

    evidence: Mapping[str, Any]
    _identity: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        canonical = _canonical(self.evidence)
        object.__setattr__(self, "evidence", _freeze_mapping(_plain(self.evidence)))
        object.__setattr__(
            self,
            "_identity",
            hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + canonical).hexdigest(),
        )

    @property
    def identity(self) -> str:
        return self._identity

    @property
    def outcome(self) -> str:
        return str(self.evidence["outcome"])

    @property
    def geometry_matched(self) -> bool:
        return self.outcome == "GEOMETRY_MATCHED"

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self.evidence), "crosswalk_identity": self.identity}
