"""Manifest-bound dense-Qwen3 split-model preflight; no engine is launched."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
from unittest.mock import Mock

import pytest

from mailcpu.computational_host import (
    ComputationalArtifactComponent,
    ComputationalArtifactManifest,
    ComputationalBackendError,
    ComputationalBackendProfile,
)
from mailcpu.gguf_hf_crosswalk import qwen3_gguf_shard_set_hf_crosswalk
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.gguf_model_set_admission import (
    GGUFModelSetAdmissionRefused,
    ModelShardComponent,
    admit_dense_qwen3_model_set,
)
from mailcpu.gguf_shard_set import GGUFShardSetGround
from mailcpu.hf_model_ground import HFModelGround
from mailcpu.qwen3_shard_set_tensor_role_ground import Qwen3ShardSetTensorRoleGround


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _u64(value: int) -> bytes:
    return struct.pack("<Q", value)


def _string(value: bytes) -> bytes:
    return _u64(len(value)) + value


def _meta(key: str, value_type: int, value: bytes) -> bytes:
    return _string(key.encode("ascii")) + _u32(value_type) + value


def _hf() -> HFModelGround:
    config = {
        "model_type": "qwen3",
        "hidden_size": 4,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "intermediate_size": 8,
        "max_position_embeddings": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "tie_word_embeddings": False,
    }
    result = Mock(spec=HFModelGround)
    result.family = "qwen3"
    result.configuration = config
    result.descriptor_digest = hashlib.sha256(repr(config).encode()).hexdigest()
    result.repository = "Qwen/Qwen3-0.6B"
    result.revision = "1" * 40
    result.observation_scope = "configuration-only"
    return result


def _role_entries():
    return [
        ("token_embd.weight", (4, 8)),
        ("output_norm.weight", (4,)),
        ("blk.0.attn_norm.weight", (4,)),
        ("blk.0.attn_q.weight", (4, 4)),
        ("blk.0.attn_k.weight", (4, 2)),
        ("blk.0.attn_v.weight", (4, 2)),
        ("blk.0.attn_output.weight", (4, 4)),
        ("blk.0.attn_q_norm.weight", (2,)),
        ("blk.0.attn_k_norm.weight", (2,)),
        ("blk.0.ffn_norm.weight", (4,)),
        ("blk.0.ffn_gate.weight", (4, 8)),
        ("blk.0.ffn_up.weight", (4, 8)),
        ("blk.0.ffn_down.weight", (8, 4)),
        ("output.weight", (4, 8)),
    ]


def _gguf_bytes(
    *,
    split_no: int,
    tensors: list[tuple[str, tuple[int, ...]]],
    token_values: tuple[bytes, ...],
    note: bytes,
) -> bytes:
    metadata = [
        _meta("general.architecture", 8, _string(b"qwen3")),
        _meta("general.alignment", 4, _u32(32)),
        _meta("split.no", 2, struct.pack("<H", split_no)),
        _meta("split.count", 2, struct.pack("<H", 2)),
        _meta("qwen3.block_count", 4, _u32(1)),
        _meta("qwen3.context_length", 4, _u32(16)),
        _meta("qwen3.embedding_length", 4, _u32(4)),
        _meta("qwen3.feed_forward_length", 4, _u32(8)),
        _meta("qwen3.attention.head_count", 4, _u32(2)),
        _meta("qwen3.attention.head_count_kv", 4, _u32(1)),
        _meta("qwen3.attention.key_length", 4, _u32(2)),
        _meta("qwen3.attention.value_length", 4, _u32(2)),
        _meta("qwen3.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        _meta("qwen3.rope.freq_base", 6, struct.pack("<f", 1e6)),
        _meta("vendor.shard_note", 8, _string(note)),
    ]
    token_array = _u32(8) + _u64(len(token_values))
    token_array += b"".join(_string(value) for value in token_values)
    metadata.append(_meta("tokenizer.ggml.tokens", 9, token_array))

    tensor_records = []
    payload_end = 0
    for position, (name, dimensions) in enumerate(tensors):
        tensor_offset = position * 256
        record = (
            _string(name.encode("utf-8"))
            + _u32(len(dimensions))
            + b"".join(_u64(dimension) for dimension in dimensions)
            + _u32(0)
            + _u64(tensor_offset)
        )
        tensor_records.append(record)
        payload_end = max(
            payload_end,
            tensor_offset + 4 * __import__("math").prod(dimensions),
        )

    header = b"GGUF" + _u32(3) + _u64(len(tensors)) + _u64(len(metadata))
    header += b"".join(metadata) + b"".join(tensor_records)
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + bytes(payload_end + 32)


def _build_artifact(root: Path):
    root.mkdir()
    roles = _role_entries()
    shard0_names = {
        "token_embd.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
    }
    shard_specs = {
        "weights/part-a.gguf": (
            0,
            [item for item in roles if item[0] in shard0_names],
            tuple(f"token-{i}".encode() for i in range(8)),
            b"small-header-note",
        ),
        "weights/part-b.gguf": (
            1,
            [item for item in roles if item[0] not in shard0_names],
            tuple(f"a-longer-token-spelling-{i}".encode() for i in range(8)),
            b"a substantially longer header note for shard two",
        ),
    }
    components = []
    paths = {}
    for relative, (index, tensors, tokens, note) in shard_specs.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _gguf_bytes(
            split_no=index,
            tensors=tensors,
            token_values=tokens,
            note=note,
        )
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        components.append(
            ComputationalArtifactComponent(
                path=relative,
                size_bytes=len(data),
                content_digest=digest,
                media_type="application/vnd.gguf",
            )
        )
        paths[index] = (relative, path, digest, len(data))

    manifest = ComputationalArtifactManifest(
        artifact_id="model:qwen3-split-test@1",
        artifact_kind="llm-model",
        components=tuple(sorted(components, key=lambda item: item.path)),
        total_size_bytes=sum(item.size_bytes for item in components),
        metadata={"model_family": "qwen3"},
    )
    grounds = []
    for index in range(2):
        relative, path, digest, size = paths[index]
        grounds.append(
            GGUFRepresentationGround.from_file(
                path,
                expected_content_digest=digest,
                expected_size_bytes=size,
            )
        )
    shard_set = GGUFShardSetGround.from_grounds(tuple(grounds))
    hf = _hf()
    crosswalk = qwen3_gguf_shard_set_hf_crosswalk(shard_set, hf)
    role_ground = Qwen3ShardSetTensorRoleGround.build(shard_set, hf)
    bindings = tuple(
        (paths[index][0], index, paths[index][2])
        for index in range(2)
    )
    profile = ComputationalBackendProfile(
        backend_id="llm.asm.sm86.qwen3.model-set-test",
        implementation_id="llm.asm.engine-abi.v1",
        implementation_digest="a" * 64,
        deterministic=False,
        effect_mode="pure",
        device="fixture-gpu",
        substrates=("gpu",),
        runtime_versions={"engine_abi": "1", "fixture": "model-set"},
        configuration={
            "artifact_manifest_digest": manifest.manifest_digest,
            "model_shard_components": bindings,
            "gguf_shard_set_digest": shard_set.descriptor_digest,
            "qwen3_gguf_shard_set_crosswalk_identity": crosswalk.identity,
            "qwen3_shard_set_tensor_role_identity": role_ground.identity,
            "supported_architectures": ("qwen3",),
            "supported_tensor_types": ("F32",),
        },
        max_input_bytes=8192,
        max_output_bytes=4096,
    )
    declared = (
        ModelShardComponent(paths[1][0], 1),
        ModelShardComponent(paths[0][0], 0),
    )
    return manifest, profile, hf, declared, paths


def test_manifest_bound_qwen3_model_set_preflight_is_order_independent(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, paths = _build_artifact(root)

    preflight = admit_dense_qwen3_model_set(
        manifest=manifest,
        artifact_root=root,
        profile=profile,
        shard_components=declared,
        hf_ground=hf,
    )
    result = preflight.to_dict()

    assert preflight.execution_admitted is False
    assert result["model_set_digest"] == profile.configuration["gguf_shard_set_digest"]
    assert [item["split_index"] for item in result["shards"]] == [0, 1]
    assert result["claims"]["complete_unique_shard_set"] is True
    assert result["claims"]["required_qwen3_role_shapes_matched"] is True
    assert result["claims"]["tokenizer_payload_bytes_compared"] is False
    assert result["claims"]["split_model_execution_admitted"] is False
    assert result["qwen3_tensor_roles"]["outcome"] == "ROLE_SHAPES_MATCHED"


def test_preflight_rehashes_every_component_before_gguf_parsing(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, paths = _build_artifact(root)
    paths[1][1].write_bytes(paths[1][1].read_bytes() + b"tamper")

    with pytest.raises(GGUFModelSetAdmissionRefused, match="bytes differ"):
        admit_dense_qwen3_model_set(
            manifest=manifest,
            artifact_root=root,
            profile=profile,
            shard_components=declared,
            hf_ground=hf,
        )


def test_preflight_refuses_component_index_disagreement(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, _ = _build_artifact(root)
    wrong = (
        ModelShardComponent("weights/part-a.gguf", 1),
        ModelShardComponent("weights/part-b.gguf", 0),
    )

    with pytest.raises(GGUFModelSetAdmissionRefused, match="GGUF split.no"):
        admit_dense_qwen3_model_set(
            manifest=manifest,
            artifact_root=root,
            profile=profile,
            shard_components=wrong,
            hf_ground=hf,
        )


def test_preflight_profile_must_bind_full_model_set_identity(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, _ = _build_artifact(root)
    bad_configuration = dict(profile.configuration)
    bad_configuration["gguf_shard_set_digest"] = "0" * 64
    bad_profile = ComputationalBackendProfile(
        backend_id=profile.backend_id,
        implementation_id=profile.implementation_id,
        implementation_digest=profile.implementation_digest,
        deterministic=profile.deterministic,
        effect_mode=profile.effect_mode,
        device=profile.device,
        substrates=profile.substrates,
        runtime_versions=profile.runtime_versions,
        configuration=bad_configuration,
        max_input_bytes=profile.max_input_bytes,
        max_output_bytes=profile.max_output_bytes,
    )

    with pytest.raises(GGUFModelSetAdmissionRefused, match="gguf_shard_set_digest"):
        admit_dense_qwen3_model_set(
            manifest=manifest,
            artifact_root=root,
            profile=bad_profile,
            shard_components=declared,
            hf_ground=hf,
        )


def test_preflight_rejects_single_file_source_ref_for_multi_file_artifact(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, _ = _build_artifact(root)
    bad_manifest = ComputationalArtifactManifest(
        artifact_id=manifest.artifact_id,
        artifact_kind=manifest.artifact_kind,
        components=manifest.components,
        total_size_bytes=manifest.total_size_bytes,
        metadata={"source_evidence": {"schema": "single-file-evidence"}},
    )

    with pytest.raises(GGUFModelSetAdmissionRefused, match="source_evidence_by_component"):
        admit_dense_qwen3_model_set(
            manifest=bad_manifest,
            artifact_root=root,
            profile=profile,
            shard_components=declared,
            hf_ground=hf,
        )

def test_external_per_component_source_refs_are_not_accepted_unless_manifest_bound(tmp_path):
    root = tmp_path / "artifact"
    manifest, profile, hf, declared, _ = _build_artifact(root)

    with pytest.raises(GGUFModelSetAdmissionRefused, match="bound inside the artifact manifest"):
        admit_dense_qwen3_model_set(
            manifest=manifest,
            artifact_root=root,
            profile=profile,
            shard_components=declared,
            hf_ground=hf,
            source_evidence_by_component={
                "weights/part-a.gguf": {"schema": "unbound"},
                "weights/part-b.gguf": {"schema": "unbound"},
            },
        )
