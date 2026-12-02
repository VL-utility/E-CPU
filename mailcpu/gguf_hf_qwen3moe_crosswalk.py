"""Evidence-bearing GGUF -> HFG configuration crosswalk for Qwen3-MoE.

This does not equate architecture names or admit neural execution. It compares
selected values observed in an exact GGUF header with a separately constructed
E-CPU HFModelGround, using a source-pinned llama.cpp conversion-key mapping.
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


SCHEMA = "mailcpu.gguf-hf-qwen3moe-crosswalk.v1"
LLAMA_CPP_REPOSITORY = "ggml-org/llama.cpp"
LLAMA_CPP_REVISION = "ee4671584cbb7da8a281e7ee846c61083fb63f58"
LLAMA_CPP_SOURCE_BLOBS = MappingProxyType({
    "conversion/base.py": "025dc479085dd8c55a8a6c0647eb5fd2231122d3",
    "conversion/qwen.py": "02e4cb3edc4a040031ad4c339bcb83d8f003700d",
    "gguf-py/gguf/constants.py": "d2b4c86b28152347ab4695e16d15a48a8c97e562",
    "src/llama-arch.cpp": "7ce297e19a85b2b48c5004ccf92b582a3d8f376e",
})

# GGUF metadata key -> HFG configuration key, comparison mode.
_INTEGER_BINDINGS = (
    ("qwen3moe.block_count", "num_hidden_layers"),
    ("qwen3moe.context_length", "max_position_embeddings"),
    ("qwen3moe.embedding_length", "hidden_size"),
    ("qwen3moe.feed_forward_length", "intermediate_size"),
    ("qwen3moe.expert_feed_forward_length", "moe_intermediate_size"),
    ("qwen3moe.expert_count", "num_experts"),
    ("qwen3moe.expert_used_count", "num_experts_per_tok"),
    ("qwen3moe.attention.head_count", "num_attention_heads"),
    ("qwen3moe.attention.head_count_kv", "num_key_value_heads"),
    ("qwen3moe.attention.key_length", "head_dim"),
    ("qwen3moe.attention.value_length", "head_dim"),
)
_FLOAT_BINDINGS = (
    ("qwen3moe.attention.layer_norm_rms_epsilon", "rms_norm_eps"),
    ("qwen3moe.rope.freq_base", "rope_theta"),
)
_FLOAT_REL_TOL = 1e-6
_FLOAT_ABS_TOL = 1e-12


class GGUFSemanticCrosswalkRefused(ValueError):
    """The GGUF/HF description pair does not satisfy the declared crosswalk."""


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
        raise GGUFSemanticCrosswalkRefused("crosswalk payload is not canonical finite JSON") from exc


@dataclass(frozen=True, slots=True)
class Qwen3MoEGGUFHFCrosswalk:
    """One verified set of GGUF/HFG configuration correspondences.

    Evidence remains asymmetric:
    - GGUF values are observed from the represented file header.
    - HFG values may be config-only transcriptions or HFR header-observed
      descriptions; this grade is retained in the descriptor.
    - No model tensors are numerically interpreted by this crosswalk.
    """

    gguf: GGUFRepresentationGround
    hfg: HFModelGround
    correspondences: tuple[Mapping[str, Any], ...]
    vocabulary_count: int
    config_evidence_scope: str
    semantic_model_ground_admitted: bool = False
    tensor_roles_admitted: bool = False
    tokenizer_semantics_admitted: bool = False
    numerical_qualification: str = "not-performed"

    def __post_init__(self) -> None:
        if not isinstance(self.gguf, GGUFRepresentationGround):
            raise TypeError("gguf must be a GGUFRepresentationGround")
        if not isinstance(self.hfg, HFModelGround):
            raise TypeError("hfg must be an HFModelGround")
        if self.config_evidence_scope != self.hfg.observation_scope:
            raise GGUFSemanticCrosswalkRefused("HFG configuration evidence scope was not preserved")
        if self.semantic_model_ground_admitted or self.tensor_roles_admitted or self.tokenizer_semantics_admitted:
            raise GGUFSemanticCrosswalkRefused("configuration crosswalk cannot self-promote semantic admissions")
        if self.numerical_qualification != "not-performed":
            raise GGUFSemanticCrosswalkRefused("configuration crosswalk cannot claim numerical qualification")
        if (
            type(self.vocabulary_count) is not int
            or self.vocabulary_count <= 0
        ):
            raise GGUFSemanticCrosswalkRefused("vocabulary_count must be a positive integer")
        if isinstance(self.correspondences, (str, bytes)) or not isinstance(
            self.correspondences, (tuple, list)
        ):
            raise GGUFSemanticCrosswalkRefused("correspondences must be a finite sequence of records")

        records: list[Mapping[str, Any]] = []
        seen_keys: set[str] = set()
        for raw in self.correspondences:
            if not isinstance(raw, Mapping):
                raise GGUFSemanticCrosswalkRefused("every correspondence must be a mapping")
            record = dict(raw)
            required = {
                "gguf_key", "hfg_configuration_key", "observed_value",
                "expected_value", "comparison", "status",
            }
            comparison = record.get("comparison")
            if comparison == "bounded-float":
                required |= {"absolute_difference", "absolute_tolerance"}
            elif comparison == "exact-array-count":
                required |= {"token_bytes_decoded"}
            if set(record) != required:
                raise GGUFSemanticCrosswalkRefused("correspondence fields differ from its comparison schema")
            gguf_key = record.get("gguf_key")
            config_key = record.get("hfg_configuration_key")
            if (
                type(gguf_key) is not str or not gguf_key
                or type(config_key) is not str or not config_key
                or gguf_key in seen_keys
            ):
                raise GGUFSemanticCrosswalkRefused("correspondence keys must be unique non-empty text")
            seen_keys.add(gguf_key)
            if record.get("status") != "matched":
                raise GGUFSemanticCrosswalkRefused("configuration crosswalk accepts only matched correspondence records")
            if comparison in {"exact-integer", "exact-text", "exact-boolean", "exact-array-count"}:
                if record["observed_value"] != record["expected_value"]:
                    raise GGUFSemanticCrosswalkRefused("exact correspondence values disagree")
                if comparison == "exact-integer" and (
                    type(record["observed_value"]) is not int
                ):
                    raise GGUFSemanticCrosswalkRefused("exact-integer correspondence is not integer-typed")
                if comparison == "exact-text" and (
                    type(record["observed_value"]) is not str
                ):
                    raise GGUFSemanticCrosswalkRefused("exact-text correspondence is not text-typed")
                if comparison == "exact-boolean" and (
                    type(record["observed_value"]) is not bool
                ):
                    raise GGUFSemanticCrosswalkRefused("exact-boolean correspondence is not boolean-typed")
                if comparison == "exact-array-count" and (
                    type(record["observed_value"]) is not int
                    or record["token_bytes_decoded"] is not False
                ):
                    raise GGUFSemanticCrosswalkRefused("token array correspondence must remain count-only")
            elif comparison == "bounded-float":
                observed_value = record["observed_value"]
                expected_value = record["expected_value"]
                difference = record["absolute_difference"]
                tolerance = record["absolute_tolerance"]
                if any(
                    type(value) not in (int, float)
                    or isinstance(value, bool)
                    or not math.isfinite(float(value))
                    for value in (observed_value, expected_value, difference, tolerance)
                ):
                    raise GGUFSemanticCrosswalkRefused("bounded-float correspondence contains non-finite values")
                if difference < 0 or tolerance < 0 or difference > tolerance:
                    raise GGUFSemanticCrosswalkRefused("bounded-float correspondence exceeds its stated tolerance")
                if abs(float(observed_value) - float(expected_value)) != float(difference):
                    raise GGUFSemanticCrosswalkRefused("bounded-float absolute difference is inconsistent")
            else:
                raise GGUFSemanticCrosswalkRefused("unknown correspondence comparison law")
            records.append(MappingProxyType(record))

        if not records:
            raise GGUFSemanticCrosswalkRefused("crosswalk must contain observed correspondences")
        if not any(
            record.get("gguf_key") == "tokenizer.ggml.tokens"
            and record.get("hfg_configuration_key") == "vocab_size"
            and record.get("observed_value") == self.vocabulary_count
            for record in records
        ):
            raise GGUFSemanticCrosswalkRefused("vocabulary_count lacks a matched tokenizer correspondence")
        object.__setattr__(self, "correspondences", tuple(records))
        _canonical(self.to_dict())

    @classmethod
    def from_grounds(
        cls,
        gguf: GGUFRepresentationGround,
        hfg: HFModelGround,
    ) -> "Qwen3MoEGGUFHFCrosswalk":
        if not isinstance(gguf, GGUFRepresentationGround):
            raise TypeError("gguf must be a GGUFRepresentationGround")
        if not isinstance(hfg, HFModelGround):
            raise TypeError("hfg must be an HFModelGround")

        if gguf.architecture != "qwen3moe":
            raise GGUFSemanticCrosswalkRefused(
                f"GGUF architecture {gguf.architecture!r} is not the pinned qwen3moe family"
            )
        if hfg.family != "qwen3_moe":
            raise GGUFSemanticCrosswalkRefused(
                f"HFG family {hfg.family!r} is not qwen3_moe"
            )
        architectures = hfg.configuration.get("architectures")
        if not isinstance(architectures, (tuple, list)) or "Qwen3MoeForCausalLM" not in architectures:
            raise GGUFSemanticCrosswalkRefused(
                "HFG architectures do not identify Qwen3MoeForCausalLM"
            )
        if not gguf.is_single_file_model:
            raise GGUFSemanticCrosswalkRefused("split GGUF requires a complete shard-set crosswalk")
        if gguf.gguf_version not in (2, 3) or gguf.byte_order != "little":
            raise GGUFSemanticCrosswalkRefused("this Qwen3-MoE conversion crosswalk supports little-endian GGUF v2/v3 only")

        observed = gguf.selected_metadata
        records: list[dict[str, Any]] = []

        for gguf_key, config_key in _INTEGER_BINDINGS:
            if gguf_key not in observed:
                raise GGUFSemanticCrosswalkRefused(f"required GGUF metadata key is absent: {gguf_key}")
            expected = hfg.configuration.get(config_key)
            actual = observed[gguf_key]
            if type(expected) is not int or type(actual) is not int:
                raise GGUFSemanticCrosswalkRefused(f"{config_key} and {gguf_key} must be integer values")
            if expected != actual:
                raise GGUFSemanticCrosswalkRefused(
                    f"configuration mismatch: {gguf_key}={actual} but HFG {config_key}={expected}"
                )
            records.append({
                "gguf_key": gguf_key,
                "hfg_configuration_key": config_key,
                "observed_value": actual,
                "expected_value": expected,
                "comparison": "exact-integer",
                "status": "matched",
            })

        for gguf_key, config_key in _FLOAT_BINDINGS:
            if gguf_key not in observed:
                raise GGUFSemanticCrosswalkRefused(f"required GGUF metadata key is absent: {gguf_key}")
            expected = hfg.configuration.get(config_key)
            actual = observed[gguf_key]
            if (
                type(expected) not in (int, float)
                or isinstance(expected, bool)
                or type(actual) not in (int, float)
                or isinstance(actual, bool)
                or not math.isfinite(float(expected))
                or not math.isfinite(float(actual))
            ):
                raise GGUFSemanticCrosswalkRefused(f"{config_key} and {gguf_key} must be finite numeric values")
            tolerance = max(_FLOAT_ABS_TOL, abs(float(expected)) * _FLOAT_REL_TOL)
            difference = abs(float(actual) - float(expected))
            if difference > tolerance:
                raise GGUFSemanticCrosswalkRefused(
                    f"configuration mismatch: {gguf_key}={actual} differs from HFG {config_key}={expected}"
                )
            records.append({
                "gguf_key": gguf_key,
                "hfg_configuration_key": config_key,
                "observed_value": float(actual),
                "expected_value": float(expected),
                "absolute_difference": difference,
                "absolute_tolerance": tolerance,
                "comparison": "bounded-float",
                "status": "matched",
            })

        if "qwen3moe.hidden_activation" in observed:
            actual_activation = observed["qwen3moe.hidden_activation"]
            expected_activation = hfg.configuration.get("hidden_act")
            if type(actual_activation) is not str or type(expected_activation) is not str:
                raise GGUFSemanticCrosswalkRefused("hidden activation metadata must be explicit text")
            if actual_activation != expected_activation:
                raise GGUFSemanticCrosswalkRefused(
                    f"configuration mismatch: qwen3moe.hidden_activation={actual_activation!r} "
                    f"but HFG hidden_act={expected_activation!r}"
                )
            records.append({
                "gguf_key": "qwen3moe.hidden_activation",
                "hfg_configuration_key": "hidden_act",
                "observed_value": actual_activation,
                "expected_value": expected_activation,
                "comparison": "exact-text",
                "status": "matched",
            })

        # Some GGUF producers preserve this MoE policy; the pinned
        # llama.cpp Qwen3-MoE converter does not write it in its Qwen class.
        # Absence therefore remains unresolved instead of inheriting a default.
        if "qwen3moe.expert_weights_norm" in observed:
            actual_norm = observed["qwen3moe.expert_weights_norm"]
            expected_norm = hfg.configuration.get("norm_topk_prob")
            if type(actual_norm) is not bool or type(expected_norm) is not bool:
                raise GGUFSemanticCrosswalkRefused("expert weight normalization policy must be explicit boolean metadata")
            if actual_norm is not expected_norm:
                raise GGUFSemanticCrosswalkRefused(
                    f"configuration mismatch: qwen3moe.expert_weights_norm={actual_norm} "
                    f"but HFG norm_topk_prob={expected_norm}"
                )
            records.append({
                "gguf_key": "qwen3moe.expert_weights_norm",
                "hfg_configuration_key": "norm_topk_prob",
                "observed_value": actual_norm,
                "expected_value": expected_norm,
                "comparison": "exact-boolean",
                "status": "matched",
            })

        token_record = observed.get("tokenizer.ggml.tokens")
        if not isinstance(token_record, Mapping) or type(token_record.get("count")) is not int:
            raise GGUFSemanticCrosswalkRefused("GGUF tokenizer token array inventory is required")
        vocabulary_count = token_record["count"]
        if vocabulary_count != hfg.configuration.get("vocab_size"):
            raise GGUFSemanticCrosswalkRefused(
                f"tokenizer vocabulary count {vocabulary_count} differs from HFG vocab_size {hfg.configuration.get('vocab_size')}"
            )
        records.append({
            "gguf_key": "tokenizer.ggml.tokens",
            "hfg_configuration_key": "vocab_size",
            "observed_value": vocabulary_count,
            "expected_value": hfg.configuration["vocab_size"],
            "comparison": "exact-array-count",
            "status": "matched",
            "token_bytes_decoded": False,
        })

        return cls(
            gguf=gguf,
            hfg=hfg,
            correspondences=tuple(records),
            vocabulary_count=vocabulary_count,
            config_evidence_scope=hfg.observation_scope,
        )

    @property
    def packed_parameter_space_digest(self) -> str | None:
        """Return MWS-003's packed coordinate identity when every tensor codec is known."""
        if not self.gguf.is_single_file_model or not self.gguf.tensor_layout_complete:
            return None
        from .packed_gguf_weight_ground import PackedGGUFParameterSpace
        return PackedGGUFParameterSpace.from_representation(self.gguf).digest

    @property
    def identity(self) -> str:
        return hashlib.sha256(
            SCHEMA.encode("utf-8") + b"\x00" + _canonical(self.to_dict())
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "gguf": {
                "descriptor_digest": self.gguf.descriptor_digest,
                "source_content_digest": self.gguf.source_content_digest,
                "architecture": self.gguf.architecture,
                "version": self.gguf.gguf_version,
                "tensor_count": len(self.gguf.tensors),
                "tensor_layout_complete": self.gguf.tensor_layout_complete,
                "packed_parameter_space_ready": self.packed_parameter_space_digest is not None,
                "packed_parameter_space_digest": self.packed_parameter_space_digest,
            },
            "hfg": {
                "descriptor_digest": self.hfg.descriptor_digest,
                "repository": self.hfg.repository,
                "revision": self.hfg.revision,
                "family": self.hfg.family,
                "observation_scope": self.hfg.observation_scope,
                "raw_configuration_file_authenticated": False,
            },
            "crosswalk_sources": {
                "repository": LLAMA_CPP_REPOSITORY,
                "revision": LLAMA_CPP_REVISION,
                "source_blobs": dict(LLAMA_CPP_SOURCE_BLOBS),
            },
            "correspondences": [dict(record) for record in self.correspondences],
            "unresolved_semantics": [
                *(
                    []
                    if any(record.get("hfg_configuration_key") == "hidden_act" for record in self.correspondences)
                    else ["HFG hidden_act is not represented in this GGUF artifact's observed metadata"]
                ),
                *(
                    []
                    if any(record.get("hfg_configuration_key") == "norm_topk_prob" for record in self.correspondences)
                    else ["HFG norm_topk_prob is not represented in this GGUF artifact's observed metadata"]
                ),
                "GGUF tokenizer token bytes are structurally indexed, not semantically decoded",
                "chat template and tokenizer behavior are not compared",
                "tensor names and shapes are not mapped to HFG operator roles",
                "Q/K normalization and exact attention/operator ordering are not proven by configuration equality",
                "MoE router scoring/selection and selected-expert normalization are not numerically qualified",
                "packed weight blocks are not dequantized",
                "KV/cache/session-state representation is not admitted",
            ],
            "evidence_status": {
                "configuration_correspondence": "matched",
                "semantic_model_ground_admitted": False,
                "tensor_roles_admitted": False,
                "tokenizer_semantics_admitted": False,
                "weights_fully_verified": False,
                "numerical_qualification": "not-performed",
                "neural_execution_performed": False,
            },
        }
