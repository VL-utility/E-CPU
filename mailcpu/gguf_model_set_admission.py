"""Pre-launch admission for explicit multi-file GGUF model artifacts.

This is a preflight/identity layer only. It deliberately does not launch the
single-file LLM-HOST-001 adapter or claim that the native engine can execute a
split model. The indexed component contract is ready for a future multi-file
host and GMS-001 native loader.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
from types import MappingProxyType
from typing import Any

from .computational_host import (
    ComputationalArtifactManifest,
    ComputationalBackendError,
    ComputationalBackendProfile,
)
from .gguf_model_ground import (
    GGUFGroundRefused,
    GGUFRepresentationGround,
    file_stat_signature,
)
from .gguf_shard_set import GGUFShardSetGround
from .gguf_hf_crosswalk import (
    GGUFHFCrosswalkRefused,
    Qwen3GGUFShardSetHFCrosswalk,
    qwen3_gguf_shard_set_hf_crosswalk,
)
from .hf_model_ground import HFModelGround
from .qwen3_shard_set_tensor_role_ground import (
    Qwen3ShardSetTensorRoleGround,
    Qwen3ShardSetTensorRoleGroundRefused,
)


class GGUFModelSetAdmissionRefused(ComputationalBackendError):
    """A multi-file GGUF artifact does not meet the explicit model-set contract."""


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ModelShardComponent:
    """One manifest component paired with its expected GGUF split index."""

    path: str
    split_index: int

    def __post_init__(self) -> None:
        if type(self.path) is not str or not self.path or "\\" in self.path or "\x00" in self.path or self.path.startswith("/"):
            raise GGUFModelSetAdmissionRefused("model shard path must be a relative POSIX path")
        normalized = PurePosixPath(self.path)
        if normalized.is_absolute() or normalized.as_posix() != self.path or any(
            part in {"", ".", ".."} for part in normalized.parts
        ):
            raise GGUFModelSetAdmissionRefused("model shard path is not canonical")
        if type(self.split_index) is not int or self.split_index < 0:
            raise GGUFModelSetAdmissionRefused("split_index must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class AdmittedModelShard:
    """Verified identity and parsed per-file Ground for one model component."""

    path: str
    split_index: int
    source_content_digest: str
    size_bytes: int
    representation_digest: str


@dataclass(frozen=True, slots=True)
class GGUFModelSetPreflight:
    """Source-bound structural admission evidence; never an execution receipt."""

    artifact_manifest_digest: str
    model_set_digest: str
    shards: tuple[AdmittedModelShard, ...]
    shard_set: GGUFShardSetGround
    qwen3_crosswalk: Qwen3GGUFShardSetHFCrosswalk
    qwen3_roles: Qwen3ShardSetTensorRoleGround
    backend_admission: Mapping[str, Any]

    @property
    def execution_admitted(self) -> bool:
        """Split execution is not admitted by this preflight implementation."""
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "mailcpu.gguf-model-set-preflight.v1",
            "artifact_manifest_digest": self.artifact_manifest_digest,
            "model_set_digest": self.model_set_digest,
            "shards": [
                {
                    "path": item.path,
                    "split_index": item.split_index,
                    "source_content_digest": item.source_content_digest,
                    "size_bytes": item.size_bytes,
                    "representation_digest": item.representation_digest,
                }
                for item in self.shards
            ],
            "gguf_shard_set": self.shard_set.to_dict(),
            "qwen3_geometry_crosswalk": self.qwen3_crosswalk.to_dict(),
            "qwen3_tensor_roles": self.qwen3_roles.to_dict(),
            "backend_admission": _plain_json(self.backend_admission),
            "claims": {
                "artifact_component_bytes_verified": True,
                "complete_unique_shard_set": True,
                "dense_qwen3_configuration_geometry_matched": True,
                "required_qwen3_role_shapes_matched": True,
                "tokenizer_payload_bytes_compared": False,
                "tokenizer_semantics_verified": False,
                "weight_payloads_verified": False,
                "operator_semantics_verified": False,
                "neural_execution_performed": False,
                "split_model_execution_admitted": False,
            },
        }


def _hash_regular_file(path: Path) -> tuple[str, int, tuple[int, int, int, int, int]]:
    if path.is_symlink():
        raise GGUFModelSetAdmissionRefused(f"model shard must not be a symlink: {path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise GGUFModelSetAdmissionRefused(f"cannot open model shard: {path}") from exc
    digest = hashlib.sha256()
    total = 0
    owned_fd: int | None = fd
    after: os.stat_result | None = None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise GGUFModelSetAdmissionRefused(f"model shard is not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=True) as stream:
            owned_fd = None
            while block := stream.read(1024 * 1024):
                digest.update(block)
                total += len(block)
            after = os.fstat(stream.fileno())
        signature_before = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        signature_after = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        if signature_before != signature_after or total != info.st_size:
            raise GGUFModelSetAdmissionRefused(f"model shard changed during identity verification: {path}")
    finally:
        if owned_fd is not None:
            os.close(owned_fd)
    assert after is not None
    return digest.hexdigest(), total, file_stat_signature(after)


def _safe_model_path(root: Path, relative_path: str) -> Path:
    cursor = root
    for part in PurePosixPath(relative_path).parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise GGUFModelSetAdmissionRefused(
                f"model shard path contains a symlink: {relative_path}"
            )
    if not cursor.is_file():
        raise GGUFModelSetAdmissionRefused(
            f"model shard component is not a regular file: {relative_path}"
        )
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise GGUFModelSetAdmissionRefused(
            f"model shard component escapes the artifact root: {relative_path}"
        )
    return resolved


def _profile_names(configuration: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = configuration.get(key)
    if not isinstance(raw, (tuple, list)) or not raw:
        raise GGUFModelSetAdmissionRefused(
            f"backend profile must declare non-empty {key}"
        )
    values = tuple(raw)
    if any(type(value) is not str or not value for value in values):
        raise GGUFModelSetAdmissionRefused(
            f"{key} must contain only non-empty strings"
        )
    if len(values) != len(set(values)):
        raise GGUFModelSetAdmissionRefused(f"{key} must contain unique values")
    return values


def admit_dense_qwen3_model_set(
    *,
    manifest: ComputationalArtifactManifest,
    artifact_root: str | os.PathLike[str],
    profile: ComputationalBackendProfile,
    shard_components: Sequence[ModelShardComponent],
    hf_ground: HFModelGround,
    source_evidence_by_component: Mapping[str, Mapping[str, Any]] | None = None,
) -> GGUFModelSetPreflight:
    """Verify a split Qwen3 artifact against GGR-001, Q3SG-001 and a profile.

    The caller explicitly associates manifest component paths with shard
    indices. The GGUF headers are then checked against those declarations;
    argument order and filename patterns carry no authority.

    A successful result is a structural preflight only. It intentionally does
    not start LLM-HOST-001 because that adapter and the native engine remain
    single-file implementations.
    """
    if not isinstance(manifest, ComputationalArtifactManifest):
        raise TypeError("manifest must be a ComputationalArtifactManifest")
    if not isinstance(profile, ComputationalBackendProfile):
        raise TypeError("profile must be a ComputationalBackendProfile")
    if not isinstance(hf_ground, HFModelGround):
        raise TypeError("hf_ground must be an HFModelGround")
    if isinstance(shard_components, (str, bytes)) or not isinstance(shard_components, Sequence):
        raise TypeError("shard_components must be a sequence of ModelShardComponent values")
    declared = tuple(shard_components)
    if len(declared) < 2:
        raise GGUFModelSetAdmissionRefused(
            "multi-file preflight requires at least two explicit shard components"
        )
    if not all(isinstance(item, ModelShardComponent) for item in declared):
        raise TypeError("every shard component must be a ModelShardComponent")
    paths = [item.path for item in declared]
    indices = [item.split_index for item in declared]
    if len(paths) != len(set(paths)):
        raise GGUFModelSetAdmissionRefused("model shard component paths must be unique")
    if sorted(indices) != list(range(len(declared))):
        raise GGUFModelSetAdmissionRefused(
            "explicit shard indices must cover each index from zero exactly once"
        )

    if "gpu" not in profile.substrates or profile.effect_mode != "pure":
        raise GGUFModelSetAdmissionRefused(
            "dense-Qwen3 model-set preflight requires a declared pure GPU backend profile"
        )
    configuration = profile.configuration
    architectures = _profile_names(configuration, "supported_architectures")
    tensor_types = _profile_names(configuration, "supported_tensor_types")
    if "qwen3" not in architectures:
        raise GGUFModelSetAdmissionRefused(
            "backend profile does not declare dense qwen3 architecture support"
        )

    root = Path(artifact_root).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise GGUFModelSetAdmissionRefused(
            "artifact_root must be an existing non-symlink directory"
        )
    root = root.resolve(strict=True)
    manifest_components = {item.path: item for item in manifest.components}
    for path in paths:
        if path not in manifest_components:
            raise GGUFModelSetAdmissionRefused(
                f"model shard component is absent from the artifact manifest: {path}"
            )

    # A single-file SourceRef cannot safely be silently re-used for a set.
    if manifest.metadata.get("source_evidence") is not None:
        raise GGUFModelSetAdmissionRefused(
            "multi-file manifests must not use one source_evidence record; "
            "use source_evidence_by_component"
        )
    manifest_evidence_map = manifest.metadata.get("source_evidence_by_component")
    if source_evidence_by_component is not None:
        if (
            not isinstance(source_evidence_by_component, Mapping)
            or not isinstance(manifest_evidence_map, Mapping)
        ):
            raise GGUFModelSetAdmissionRefused(
                "source_evidence_by_component must be a mapping bound inside the artifact manifest"
            )
        if dict(source_evidence_by_component) != dict(manifest_evidence_map):
            raise GGUFModelSetAdmissionRefused(
                "per-component SourceRefs must be identical to the records bound inside the artifact manifest"
            )
    evidence_map = manifest_evidence_map
    if evidence_map is not None:
        if (
            not isinstance(evidence_map, Mapping)
            or set(evidence_map) != set(paths)
            or any(not isinstance(value, Mapping) for value in evidence_map.values())
        ):
            raise GGUFModelSetAdmissionRefused(
                "source_evidence_by_component must bind a SourceRef wrapper for exactly each selected shard path"
            )

    # Validate optional per-shard SourceRefs through the canonical single-file
    # verifier. Import lazily so this preflight stays independent of the host
    # adapter's class initialization path.
    from .llm_asm_host import validate_source_evidence

    grounds_by_index: dict[int, GGUFRepresentationGround] = {}
    records_by_index: dict[int, AdmittedModelShard] = {}
    for item in declared:
        component = manifest_components[item.path]
        model_path = _safe_model_path(root, item.path)
        digest, size, signature = _hash_regular_file(model_path)
        if digest != component.content_digest or size != component.size_bytes:
            raise GGUFModelSetAdmissionRefused(
                f"model shard bytes differ from the artifact manifest: {item.path}"
            )
        evidence = evidence_map.get(item.path) if evidence_map is not None else None
        if evidence is not None:
            validate_source_evidence(
                evidence,
                expected_content_digest=digest,
                expected_size_bytes=size,
            )
        try:
            ground = GGUFRepresentationGround.from_file(
                model_path,
                expected_content_digest=digest,
                expected_size_bytes=size,
                expected_stat_signature=signature,
            )
        except GGUFGroundRefused as exc:
            raise GGUFModelSetAdmissionRefused(
                f"GGUF representation Ground refused {item.path}: {exc}"
            ) from exc
        if ground.shard_index != item.split_index:
            raise GGUFModelSetAdmissionRefused(
                f"GGUF split.no for {item.path} is {ground.shard_index}, "
                f"not declared index {item.split_index}"
            )
        if ground.shard_count != len(declared):
            raise GGUFModelSetAdmissionRefused(
                f"GGUF split.count for {item.path} is {ground.shard_count}, "
                f"not component count {len(declared)}"
            )
        grounds_by_index[item.split_index] = ground
        records_by_index[item.split_index] = AdmittedModelShard(
            path=item.path,
            split_index=item.split_index,
            source_content_digest=digest,
            size_bytes=size,
            representation_digest=ground.descriptor_digest,
        )

    grounds = tuple(grounds_by_index[index] for index in range(len(declared)))
    try:
        shard_set = GGUFShardSetGround.from_grounds(grounds)
    except GGUFGroundRefused as exc:
        raise GGUFModelSetAdmissionRefused(
            f"GGUF shard-set Ground refused the selected components: {exc}"
        ) from exc

    report = shard_set.admission_report(
        supported_architectures=architectures,
        supported_tensor_types=tensor_types,
    )
    if not report["admitted"]:
        raise GGUFModelSetAdmissionRefused(
            "GGUF shard-set is not admitted by this backend profile: "
            + "; ".join(report["reasons"])
        )
    if shard_set.architecture != "qwen3":
        raise GGUFModelSetAdmissionRefused(
            "the first multi-file model-set profile supports dense qwen3 only"
        )

    try:
        crosswalk = qwen3_gguf_shard_set_hf_crosswalk(shard_set, hf_ground)
        roles = Qwen3ShardSetTensorRoleGround.build(shard_set, hf_ground)
    except (GGUFHFCrosswalkRefused, Qwen3ShardSetTensorRoleGroundRefused) as exc:
        raise GGUFModelSetAdmissionRefused(
            f"Qwen3 shard-set structural Ground refused: {exc}"
        ) from exc
    if roles.evidence.get("outcome") != "ROLE_SHAPES_MATCHED":
        raise GGUFModelSetAdmissionRefused(
            "Qwen3 required tensor-role shapes are not completely matched"
        )

    component_bindings = tuple(
        (records_by_index[index].path, index, records_by_index[index].source_content_digest)
        for index in range(len(declared))
    )
    expected_bindings = {
        "artifact_manifest_digest": manifest.manifest_digest,
        "model_shard_components": component_bindings,
        "gguf_shard_set_digest": shard_set.descriptor_digest,
        "qwen3_gguf_shard_set_crosswalk_identity": crosswalk.identity,
        "qwen3_shard_set_tensor_role_identity": roles.identity,
        "supported_architectures": architectures,
        "supported_tensor_types": tensor_types,
    }
    for key, expected in expected_bindings.items():
        if configuration.get(key) != expected:
            raise GGUFModelSetAdmissionRefused(
                f"backend profile configuration must bind {key}={expected!r}"
            )

    ordered_records = tuple(records_by_index[index] for index in range(len(declared)))
    return GGUFModelSetPreflight(
        artifact_manifest_digest=manifest.manifest_digest,
        model_set_digest=shard_set.descriptor_digest,
        shards=ordered_records,
        shard_set=shard_set,
        qwen3_crosswalk=crosswalk,
        qwen3_roles=roles,
        backend_admission=_freeze_json(report),
    )
