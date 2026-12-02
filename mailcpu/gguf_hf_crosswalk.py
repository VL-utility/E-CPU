"""Dense Qwen3 GGUF/HFG geometry correspondence.

This module provides the shared HFG binding and dense-Qwen3 metadata crosswalk
used by Qwen3 tensor-role mapping. It checks source-bound configuration fields
against one admitted GGUF representation; it does not admit neural semantics,
tensor payload equivalence, or numerical correctness.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping

from .gguf_model_ground import GGUFRepresentationGround
from .hf_model_ground import HFModelGround
from .gguf_shard_set import GGUFShardSetGround


SCHEMA = "mailcpu.qwen3-gguf-hf-crosswalk.v1"
LLAMA_CPP_REPOSITORY = "ggml-org/llama.cpp"
LLAMA_CPP_REVISION = "ee4671584cbb7da8a281e7ee846c61083fb63f58"
SOURCE_BLOBS = MappingProxyType({
    "conversion/base.py": "025dc479085dd8c55a8a6c0647eb5fd2231122d3",
    "conversion/qwen.py": "02e4cb3edc4a040031ad4c339bcb83d8f003700d",
    "gguf-py/gguf/tensor_mapping.py": "3fe84b7d1f338f6e092f698909c2f314316a3720",
    "gguf-py/gguf/constants.py": "d2b4c86b28152347ab4695e16d15a48a8c97e562",
    "src/llama-arch.cpp": "7ce297e19a85b2b48c5004ccf92b582a3d8f376e",
    "src/models/qwen3.cpp": "5059166e8220a7f9280fbbeaa51b0527aae83f1e",
})
_FLOAT_REL_TOL = 1e-7
_FLOAT_ABS_TOL = 1e-12

_INTEGER_BINDINGS = (
    ("qwen3.block_count", "num_hidden_layers"),
    ("qwen3.context_length", "max_position_embeddings"),
    ("qwen3.embedding_length", "hidden_size"),
    ("qwen3.feed_forward_length", "intermediate_size"),
    ("qwen3.attention.head_count", "num_attention_heads"),
    ("qwen3.attention.head_count_kv", "num_key_value_heads"),
    ("qwen3.attention.key_length", "head_dim"),
    ("qwen3.attention.value_length", "head_dim"),
)
_FLOAT_BINDINGS = (
    ("qwen3.attention.layer_norm_rms_epsilon", "rms_norm_eps"),
    ("qwen3.rope.freq_base", "rope_theta"),
)


class GGUFHFCrosswalkRefused(ValueError):
    """Dense-Qwen3 configuration fields do not agree with the admitted GGUF metadata."""


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GGUFHFCrosswalkRefused("Qwen3 crosswalk is not canonical finite JSON") from exc


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _sha256(value: Any, label: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise GGUFHFCrosswalkRefused(f"{label} must be lowercase SHA-256")
    return value


def _hfg_binding(hf: HFModelGround) -> tuple[str, Mapping[str, Any], str, str, str, str]:
    """Return and validate the identity surface shared by HF/GGUF crosswalks."""
    if not isinstance(hf, HFModelGround):
        raise TypeError("hf must be an HFModelGround")
    family = hf.family
    config = hf.configuration
    if type(family) is not str or not family or not isinstance(config, Mapping):
        raise GGUFHFCrosswalkRefused("HFG family/configuration binding is incomplete")
    if config.get("model_type") != family:
        raise GGUFHFCrosswalkRefused("HFG family differs from configuration model_type")
    digest = _sha256(hf.descriptor_digest, "HFG descriptor digest")
    repository = hf.repository
    revision = hf.revision
    scope = hf.observation_scope
    if (
        type(repository) is not str or not repository
        or type(revision) is not str or not revision
        or type(scope) is not str or not scope
    ):
        raise GGUFHFCrosswalkRefused("HFG source identity or observation scope is incomplete")
    return family, config, digest, repository, revision, scope


@dataclass(frozen=True, slots=True)
class Qwen3GGUFHFCrosswalk:
    """Immutable identity for one matched dense-Qwen3 configuration relation."""

    evidence: Mapping[str, Any]
    identity: str

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, Mapping):
            raise GGUFHFCrosswalkRefused("crosswalk evidence must be a mapping")
        canonical = _canonical(dict(self.evidence))
        expected = hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + canonical).hexdigest()
        if _sha256(self.identity, "crosswalk identity") != expected:
            raise GGUFHFCrosswalkRefused("crosswalk identity does not match its evidence")
        if self.evidence.get("schema") != SCHEMA or self.evidence.get("outcome") != "GEOMETRY_MATCHED":
            raise GGUFHFCrosswalkRefused("dense-Qwen3 crosswalk must have GEOMETRY_MATCHED evidence")
        object.__setattr__(self, "evidence", _freeze(dict(self.evidence)))

    @property
    def outcome(self) -> str:
        return str(self.evidence["outcome"])

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self.evidence), "identity": self.identity}


def qwen3_gguf_hf_crosswalk(
    gguf: GGUFRepresentationGround,
    hf: HFModelGround,
) -> Qwen3GGUFHFCrosswalk:
    """Check source-pinned Qwen3 metadata against HFG fields; refuse partial matches."""
    if not isinstance(gguf, GGUFRepresentationGround):
        raise TypeError("gguf must be a GGUFRepresentationGround")
    family, config, hf_digest, hf_repository, hf_revision, hf_scope = _hfg_binding(hf)
    if family != "qwen3" or gguf.architecture != "qwen3":
        raise GGUFHFCrosswalkRefused("this crosswalk admits the dense qwen3 family only")
    if not gguf.is_single_file_model:
        raise GGUFHFCrosswalkRefused("dense-Qwen3 crosswalk requires a complete single-file GGUF")
    if gguf.gguf_version not in (2, 3) or gguf.byte_order != "little":
        raise GGUFHFCrosswalkRefused("dense-Qwen3 crosswalk requires little-endian GGUF v2/v3")

    records: list[dict[str, Any]] = []
    observed = gguf.selected_metadata
    for gguf_key, hf_key in _INTEGER_BINDINGS:
        if gguf_key not in observed:
            raise GGUFHFCrosswalkRefused(f"required GGUF metadata key is absent: {gguf_key}")
        actual = observed[gguf_key]
        expected = config.get(hf_key)
        if type(actual) is not int or type(expected) is not int or actual != expected:
            raise GGUFHFCrosswalkRefused(
                f"Qwen3 geometry mismatch: {gguf_key}={actual!r}, HFG {hf_key}={expected!r}"
            )
        records.append({
            "gguf_key": gguf_key,
            "hfg_key": hf_key,
            "observed_value": actual,
            "expected_value": expected,
            "comparison": "exact-integer",
            "status": "matched",
        })

    for gguf_key, hf_key in _FLOAT_BINDINGS:
        if gguf_key not in observed:
            raise GGUFHFCrosswalkRefused(f"required GGUF metadata key is absent: {gguf_key}")
        actual = observed[gguf_key]
        expected = config.get(hf_key)
        if any(
            type(value) not in (int, float) or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in (actual, expected)
        ):
            raise GGUFHFCrosswalkRefused(f"Qwen3 float metadata {gguf_key} / {hf_key} is invalid")
        tolerance = max(_FLOAT_ABS_TOL, abs(float(expected)) * _FLOAT_REL_TOL)
        difference = abs(float(actual) - float(expected))
        if difference > tolerance:
            raise GGUFHFCrosswalkRefused(
                f"Qwen3 float geometry mismatch: {gguf_key}={actual!r}, HFG {hf_key}={expected!r}"
            )
        records.append({
            "gguf_key": gguf_key,
            "hfg_key": hf_key,
            "observed_value": float(actual),
            "expected_value": float(expected),
            "absolute_difference": difference,
            "absolute_tolerance": tolerance,
            "comparison": "bounded-float",
            "status": "matched",
        })

    tokens = observed.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, Mapping) or type(tokens.get("count")) is not int:
        raise GGUFHFCrosswalkRefused("GGUF tokenizer token-array inventory is required")
    vocab_size = config.get("vocab_size")
    if type(vocab_size) is not int or tokens["count"] != vocab_size:
        raise GGUFHFCrosswalkRefused(
            f"Qwen3 tokenizer token count {tokens.get('count')!r} differs from HFG vocab_size {vocab_size!r}"
        )
    records.append({
        "gguf_key": "tokenizer.ggml.tokens",
        "hfg_key": "vocab_size",
        "observed_value": tokens["count"],
        "expected_value": vocab_size,
        "comparison": "exact-array-count",
        "token_bytes_decoded": False,
        "status": "matched",
    })

    evidence = {
        "schema": SCHEMA,
        "outcome": "GEOMETRY_MATCHED",
        "gguf": {
            "representation_digest": gguf.descriptor_digest,
            "source_content_digest": gguf.source_content_digest,
            "architecture": gguf.architecture,
            "format_version": gguf.gguf_version,
            "tensor_count": len(gguf.tensors),
        },
        "hfg": {
            "descriptor_digest": hf_digest,
            "repository": hf_repository,
            "revision": hf_revision,
            "family": family,
            "observation_scope": hf_scope,
            "raw_configuration_file_authenticated": False,
        },
        "source_mapping": {
            "repository": LLAMA_CPP_REPOSITORY,
            "revision": LLAMA_CPP_REVISION,
            "source_blobs": dict(SOURCE_BLOBS),
        },
        "correspondences": records,
        "claims": {
            "configuration_geometry_matched": True,
            "tensor_roles_mapped": False,
            "tokenizer_semantics_verified": False,
            "weight_payloads_verified": False,
            "numerical_equivalence_verified": False,
            "neural_execution_performed": False,
        },
    }
    identity = hashlib.sha256(SCHEMA.encode("utf-8") + b"\x00" + _canonical(evidence)).hexdigest()
    return Qwen3GGUFHFCrosswalk(evidence, identity)



SHARD_SET_SCHEMA = "mailcpu.qwen3-gguf-shard-set-hf-crosswalk.v1"


@dataclass(frozen=True, slots=True)
class Qwen3GGUFShardSetHFCrosswalk:
    """Source-bound dense-Qwen3 configuration relation over a complete shard set."""

    evidence: Mapping[str, Any]
    identity: str

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, Mapping):
            raise GGUFHFCrosswalkRefused("shard-set crosswalk evidence must be a mapping")
        canonical = _canonical(dict(self.evidence))
        expected = hashlib.sha256(
            SHARD_SET_SCHEMA.encode("utf-8") + b"\\x00" + canonical
        ).hexdigest()
        if _sha256(self.identity, "shard-set crosswalk identity") != expected:
            raise GGUFHFCrosswalkRefused(
                "shard-set crosswalk identity does not match its evidence"
            )
        if (
            self.evidence.get("schema") != SHARD_SET_SCHEMA
            or self.evidence.get("outcome") != "GEOMETRY_MATCHED"
        ):
            raise GGUFHFCrosswalkRefused(
                "Qwen3 shard-set crosswalk must have GEOMETRY_MATCHED evidence"
            )
        object.__setattr__(self, "evidence", _freeze(dict(self.evidence)))

    @property
    def outcome(self) -> str:
        return str(self.evidence["outcome"])

    def to_dict(self) -> dict[str, Any]:
        return {**_plain(self.evidence), "identity": self.identity}


def qwen3_gguf_shard_set_hf_crosswalk(
    gguf: GGUFShardSetGround,
    hf: HFModelGround,
) -> Qwen3GGUFShardSetHFCrosswalk:
    """Compare common Qwen3 metadata across all GGUF shards with one HFG Ground.

    The result proves only source-bound configuration correspondence and
    tokenizer ARRAY element-type/count agreement. Token bytes are not decoded
    or compared; tensor roles, packed values and numerical behavior remain
    separate obligations.
    """
    if not isinstance(gguf, GGUFShardSetGround):
        raise TypeError("gguf must be a GGUFShardSetGround")
    family, config, hf_digest, hf_repository, hf_revision, hf_scope = _hfg_binding(hf)
    if family != "qwen3" or gguf.architecture != "qwen3":
        raise GGUFHFCrosswalkRefused(
            "this crosswalk admits the dense qwen3 family only"
        )
    if any(
        shard.gguf_version not in (2, 3) or shard.byte_order != "little"
        for shard in gguf.shards
    ):
        raise GGUFHFCrosswalkRefused(
            "dense-Qwen3 shard-set crosswalk requires little-endian GGUF v2/v3"
        )

    records: list[dict[str, Any]] = []
    observed = gguf.shared_selected_metadata
    for gguf_key, hf_key in _INTEGER_BINDINGS:
        if gguf_key not in observed:
            raise GGUFHFCrosswalkRefused(
                f"required common GGUF metadata key is absent across shards: {gguf_key}"
            )
        actual = observed[gguf_key]
        expected = config.get(hf_key)
        if type(actual) is not int or type(expected) is not int or actual != expected:
            raise GGUFHFCrosswalkRefused(
                f"Qwen3 shard-set geometry mismatch: {gguf_key}={actual!r}, "
                f"HFG {hf_key}={expected!r}"
            )
        records.append({
            "gguf_key": gguf_key,
            "hfg_key": hf_key,
            "observed_value": actual,
            "expected_value": expected,
            "comparison": "exact-integer-common-to-all-shards",
            "status": "matched",
        })

    for gguf_key, hf_key in _FLOAT_BINDINGS:
        if gguf_key not in observed:
            raise GGUFHFCrosswalkRefused(
                f"required common GGUF metadata key is absent across shards: {gguf_key}"
            )
        actual = observed[gguf_key]
        expected = config.get(hf_key)
        if any(
            type(value) not in (int, float) or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in (actual, expected)
        ):
            raise GGUFHFCrosswalkRefused(
                f"Qwen3 shard-set float metadata {gguf_key} / {hf_key} is invalid"
            )
        tolerance = max(_FLOAT_ABS_TOL, abs(float(expected)) * _FLOAT_REL_TOL)
        difference = abs(float(actual) - float(expected))
        if difference > tolerance:
            raise GGUFHFCrosswalkRefused(
                f"Qwen3 shard-set float geometry mismatch: {gguf_key}={actual!r}, "
                f"HFG {hf_key}={expected!r}"
            )
        records.append({
            "gguf_key": gguf_key,
            "hfg_key": hf_key,
            "observed_value": float(actual),
            "expected_value": float(expected),
            "absolute_difference": difference,
            "absolute_tolerance": tolerance,
            "comparison": "bounded-float-common-to-all-shards",
            "status": "matched",
        })

    tokens = observed.get("tokenizer.ggml.tokens")
    if (
        not isinstance(tokens, Mapping)
        or type(tokens.get("count")) is not int
        or type(tokens.get("element_type")) is not int
        or tokens.get("element_type") != 8
        or tokens.get("payload_verified") is not False
        or tokens.get("payload_bytes_compared") is not False
    ):
        raise GGUFHFCrosswalkRefused(
            "common GGUF tokenizer token ARRAY must have the expected STRING element type"
        )
    vocab_size = config.get("vocab_size")
    if type(vocab_size) is not int or tokens["count"] != vocab_size:
        raise GGUFHFCrosswalkRefused(
            f"Qwen3 shard-set tokenizer token count {tokens.get('count')!r} "
            f"differs from HFG vocab_size {vocab_size!r}"
        )
    records.append({
        "gguf_key": "tokenizer.ggml.tokens",
        "hfg_key": "vocab_size",
        "observed_value": tokens["count"],
        "expected_value": vocab_size,
        "comparison": "exact-common-array-count-and-string-element-type",
        "token_bytes_decoded": False,
        "token_payloads_compared_across_shards": False,
        "status": "matched",
    })

    aggregate = gguf.to_dict()
    evidence = {
        "schema": SHARD_SET_SCHEMA,
        "outcome": "GEOMETRY_MATCHED",
        "gguf_shard_set": {
            "representation_digest": gguf.descriptor_digest,
            "architecture": gguf.architecture,
            "shard_count": gguf.shard_count,
            "tensor_count": gguf.tensor_count,
            "shards": aggregate["shards"],
        },
        "hfg": {
            "descriptor_digest": hf_digest,
            "repository": hf_repository,
            "revision": hf_revision,
            "family": family,
            "observation_scope": hf_scope,
            "raw_configuration_file_authenticated": False,
        },
        "source_mapping": {
            "repository": LLAMA_CPP_REPOSITORY,
            "revision": LLAMA_CPP_REVISION,
            "source_blobs": dict(SOURCE_BLOBS),
        },
        "correspondences": records,
        "claims": {
            "configuration_geometry_matched": True,
            "tensor_roles_mapped": False,
            "tokenizer_array_structure_matched": True,
            "tokenizer_payloads_compared_across_shards": False,
            "tokenizer_semantics_verified": False,
            "weight_payloads_verified": False,
            "numerical_equivalence_verified": False,
            "neural_execution_performed": False,
        },
    }
    identity = hashlib.sha256(
        SHARD_SET_SCHEMA.encode("utf-8") + b"\\x00" + _canonical(evidence)
    ).hexdigest()
    return Qwen3GGUFShardSetHFCrosswalk(evidence, identity)
