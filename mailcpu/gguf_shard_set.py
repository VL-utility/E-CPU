"""Complete, source-bound composition of multi-file GGUF representations.

This layer composes already parsed per-file GGUF Grounds. It does not parse
files, decode weights, establish model semantics, or qualify numerical output.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from types import MappingProxyType
from typing import Any

from .gguf_model_ground import GGUFGroundRefused, GGUFRepresentationGround


def _plain(value: Any) -> Any:
    """Detach immutable parser values into canonical JSON-compatible values."""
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
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise GGUFGroundRefused(
            "GGUF shard-set descriptor is not canonical finite JSON"
        ) from exc


@dataclass(frozen=True, slots=True)
class GGUFShardSetGround:
    """One complete, ordered set of GGUF files describing a split model.

    Completeness here means that every declared shard index is present exactly
    once and that the per-file representations agree on the fields required
    for safe composition. It is not semantic-model or numerical admission.
    """

    shards: tuple[GGUFRepresentationGround, ...]
    _shared_metadata: Mapping[str, Any] = field(init=False, repr=False, compare=False)
    _tensor_names: tuple[str, ...] = field(init=False, repr=False, compare=False)

    SCHEMA = "mailcpu.gguf-shard-set-ground.v1"
    _PER_SHARD_METADATA = frozenset({"split.no"})

    def __post_init__(self) -> None:
        if isinstance(self.shards, (str, bytes)) or not isinstance(
            self.shards, Sequence
        ):
            raise GGUFGroundRefused("shards must be a non-empty sequence of GGUF Grounds")
        shards = tuple(self.shards)
        if not shards:
            raise GGUFGroundRefused("a shard set must contain at least one GGUF Ground")
        if not all(isinstance(shard, GGUFRepresentationGround) for shard in shards):
            raise GGUFGroundRefused(
                "every shard must be a parsed GGUFRepresentationGround"
            )
        if any(
            "split.no" not in shard.selected_metadata
            or "split.count" not in shard.selected_metadata
            for shard in shards
        ):
            raise GGUFGroundRefused(
                "every member of a GGUF shard set must explicitly declare split.no and split.count"
            )

        declared_counts = {shard.shard_count for shard in shards}
        if len(declared_counts) != 1:
            raise GGUFGroundRefused("GGUF shards declare inconsistent split counts")
        declared_count = next(iter(declared_counts))
        indices = [shard.shard_index for shard in shards]
        if len(shards) != declared_count or sorted(indices) != list(
            range(declared_count)
        ):
            raise GGUFGroundRefused(
                "shard set is incomplete: expected each index from zero through "
                f"{declared_count - 1} exactly once"
            )

        shards = tuple(sorted(shards, key=lambda shard: shard.shard_index))
        source_digests = [shard.source_content_digest for shard in shards]
        if len(source_digests) != len(set(source_digests)):
            raise GGUFGroundRefused(
                "one source content digest cannot identify multiple shard indices"
            )

        first = shards[0]
        invariant_fields = (
            "gguf_version",
            "byte_order",
            "alignment",
            "architecture",
            "codec_registry_schema",
            "gguf_spec_revision",
            "gguf_spec_blob_sha",
            "ggml_registry_blob_sha",
            "ggml_layout_blob_sha",
        )
        for field_name in invariant_fields:
            expected = getattr(first, field_name)
            if any(getattr(shard, field_name) != expected for shard in shards[1:]):
                raise GGUFGroundRefused(
                    f"GGUF shards disagree on shared format field {field_name}"
                )

        # Compare every selected metadata key present in all shards. The split
        # index is the sole intentionally per-file value in this selected set.
        shared_keys = set(first.selected_metadata)
        for shard in shards[1:]:
            shared_keys.intersection_update(shard.selected_metadata)
        shared_keys.difference_update(self._PER_SHARD_METADATA)
        shared_metadata: dict[str, Any] = {}
        for key in sorted(shared_keys):
            values = [_plain(shard.selected_metadata[key]) for shard in shards]
            # Selected ARRAY records contain file-relative offsets and encoded
            # header lengths. Those coordinates naturally vary by shard and
            # are already bound by each shard's representation digest. Compare
            # only the structural facts this metadata-only Ground observes.
            if all(
                isinstance(value, Mapping)
                and {"element_type", "count", "payload_verified"}.issubset(value)
                for value in values
            ):
                if any(
                    type(value["element_type"]) is not int
                    or type(value["count"]) is not int
                    or value["count"] < 0
                    or value["payload_verified"] is not False
                    for value in values
                ):
                    raise GGUFGroundRefused(
                        f"GGUF array metadata key {key!r} has invalid structural evidence"
                    )
                projected = [
                    {
                        "element_type": value["element_type"],
                        "element_type_name": value.get("element_type_name"),
                        "count": value["count"],
                        "payload_verified": False,
                        "payload_bytes_compared": False,
                    }
                    for value in values
                ]
                encoded = [_canonical(value) for value in projected]
                if any(value != encoded[0] for value in encoded[1:]):
                    raise GGUFGroundRefused(
                        f"GGUF shards disagree on shared metadata key {key!r}"
                    )
                shared_metadata[key] = projected[0]
                continue
            encoded = [_canonical(value) for value in values]
            if any(value != encoded[0] for value in encoded[1:]):
                raise GGUFGroundRefused(
                    f"GGUF shards disagree on shared metadata key {key!r}"
                )
            shared_metadata[key] = values[0]

        # Tensor names form the model-wide address namespace. Duplicate names
        # are ambiguous even where the corresponding byte spans are disjoint.
        names: dict[str, int] = {}
        for shard in shards:
            for tensor in shard.tensors:
                previous = names.get(tensor.name)
                if previous is not None:
                    raise GGUFGroundRefused(
                        f"tensor name {tensor.name!r} occurs in shards "
                        f"{previous} and {shard.shard_index}"
                    )
                names[tensor.name] = shard.shard_index

        object.__setattr__(self, "shards", shards)
        object.__setattr__(self, "_shared_metadata", _freeze(shared_metadata))
        object.__setattr__(self, "_tensor_names", tuple(sorted(names)))

    @classmethod
    def from_grounds(
        cls, grounds: Sequence[GGUFRepresentationGround]
    ) -> "GGUFShardSetGround":
        """Compose already parsed per-file representations in any input order."""
        return cls(tuple(grounds))

    @property
    def shared_selected_metadata(self) -> Mapping[str, Any]:
        """Common selected metadata, with ARRAY payload bytes explicitly unexamined."""
        return self._shared_metadata

    @property
    def shard_count(self) -> int:
        return len(self.shards)

    @property
    def architecture(self) -> str | None:
        return self.shards[0].architecture

    @property
    def tensor_count(self) -> int:
        return sum(len(shard.tensors) for shard in self.shards)

    @property
    def tensor_names(self) -> tuple[str, ...]:
        return self._tensor_names

    @property
    def tensor_layout_complete(self) -> bool:
        return all(shard.tensor_layout_complete for shard in self.shards)

    @property
    def known_tensor_types(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    name
                    for shard in self.shards
                    for name in shard.known_tensor_types
                }
            )
        )

    @property
    def unknown_tensor_types(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    name
                    for shard in self.shards
                    for name in shard.unknown_tensor_types
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        first = self.shards[0]
        return {
            "schema": self.SCHEMA,
            "format": {
                "name": "GGUF",
                "version": first.gguf_version,
                "byte_order": first.byte_order,
                "alignment": first.alignment,
            },
            "model_hints": {
                "architecture": first.architecture,
                "split_count": self.shard_count,
            },
            "shared_selected_metadata": _plain(self._shared_metadata),
            "shards": [
                {
                    "split_index": shard.shard_index,
                    "source": {
                        "content_digest": shard.source_content_digest,
                        "size_bytes": shard.source_size_bytes,
                        "scope": "complete-object",
                    },
                    "representation_digest": shard.descriptor_digest,
                    "tensor_count": len(shard.tensors),
                    "tensor_names": sorted(tensor.name for tensor in shard.tensors),
                }
                for shard in self.shards
            ],
            "tensors": {
                "count": self.tensor_count,
                "names": list(self.tensor_names),
                "layout_complete": self.tensor_layout_complete,
                "known_types": list(self.known_tensor_types),
                "unknown_types": list(self.unknown_tensor_types),
            },
            "codec_registry": _plain(first.to_dict()["codec_registry"]),
            "evidence": {
                "shard_index_coverage": "complete-and-unique",
                "shared_format_metadata": "consistent",
                "tensor_name_namespace": "unique",
                "semantic_model_ground_admitted": False,
                "weights_fully_verified": False,
                "neural_execution_performed": False,
                "numeric_qualification": "not-performed",
            },
        }

    @property
    def descriptor_digest(self) -> str:
        """Domain-separated identity of the ordered aggregate descriptor."""
        return hashlib.sha256(
            self.SCHEMA.encode("utf-8") + b"\x00" + _canonical(self.to_dict())
        ).hexdigest()

    def tensor_address(self, name: str) -> dict[str, Any]:
        """Resolve a model-wide tensor name to its exact source shard and span."""
        if type(name) is not str or not name:
            raise GGUFGroundRefused("tensor name must be non-empty text")
        for shard in self.shards:
            for tensor in shard.tensors:
                if tensor.name == name:
                    return {
                        "source_content_digest": shard.source_content_digest,
                        "shard_index": shard.shard_index,
                        "shard_count": self.shard_count,
                        "representation_digest": shard.descriptor_digest,
                        "tensor": tensor.to_dict(),
                        "address_scope": "GGUF-shard-file-relative-bytes",
                        "parameter_semantics_verified": False,
                    }
        raise GGUFGroundRefused(
            "tensor name is not present in the composed shard-set directory"
        )

    def admission_report(
        self,
        *,
        supported_architectures: Sequence[str],
        supported_tensor_types: Sequence[str],
    ) -> dict[str, Any]:
        """Check representation coverage against explicit backend declarations.

        A positive result only admits this representation to a backend's
        declared architecture/codec surface. It does not qualify operators,
        tensor payload values, model output, or recurrent-state semantics.
        """
        for supplied, name in (
            (supported_architectures, "supported_architectures"),
            (supported_tensor_types, "supported_tensor_types"),
        ):
            if isinstance(supplied, (str, bytes)) or not isinstance(
                supplied, Sequence
            ):
                raise GGUFGroundRefused(f"{name} must be a sequence of names")
            if any(type(item) is not str or not item for item in supplied):
                raise GGUFGroundRefused(f"{name} must contain non-empty text names")

        architectures = tuple(supported_architectures)
        tensor_types = tuple(supported_tensor_types)
        reasons: list[str] = []
        if not self.architecture:
            reasons.append("general.architecture is absent")
        elif self.architecture not in architectures:
            reasons.append(
                f"architecture {self.architecture!r} is not declared by this backend"
            )
        if not self.tensor_layout_complete:
            reasons.append(
                "one or more tensor type codes have no admitted byte-layout descriptor"
            )
        unsupported = sorted(set(self.known_tensor_types) - set(tensor_types))
        if unsupported:
            reasons.append(
                "backend does not declare tensor types: " + ", ".join(unsupported)
            )

        admitted = not reasons
        return {
            "admitted": admitted,
            "admission_scope": (
                "complete-shard-representation-and-declared-backend-codec-coverage-only"
            ),
            "reasons": reasons,
            "architecture": self.architecture,
            "shard_count": self.shard_count,
            "tensor_count": self.tensor_count,
            "known_tensor_types": list(self.known_tensor_types),
            "unknown_tensor_types": list(self.unknown_tensor_types),
            "descriptor_digest": self.descriptor_digest,
            "semantic_model_ground_admitted": False,
            "weights_fully_verified": False,
            "numeric_qualification": "not-performed",
        }
