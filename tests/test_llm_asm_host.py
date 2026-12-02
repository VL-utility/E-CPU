"""Integration tests for the E-CPU resident llm.asm Engine ABI v1 host."""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
import platform
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in {"x86_64", "amd64"},
    reason="llm.asm Engine ABI host adapter currently requires Linux x86-64",
)

from mailcpu.computational_host import (
    ComputationalBackendError,
    ComputationalBackendProfile,
    ComputationalHostRequest,
    LocalComputationalHost,
    admit_computational_artifact_directory,
    make_computational_host_operator,
)
from mailcpu.llm_asm_host import (
    IMPLEMENTATION_ID,
    LlmAsmEngineAdapter,
    llm_asm_adapter_digest,
    llm_asm_engine_digest,
    validate_source_evidence,
)
from mailcpu.gguf_model_ground import GGUFRepresentationGround


FAKE_ENGINE = r'''#!/usr/bin/env python3
"""Tiny Engine ABI v1 peer. It is a protocol fixture, not an inference engine."""
import struct
import sys
import time

BEGIN, NEXT, CANCEL = 0x1001, 0x1002, 0x1003
READY, TOKEN, END, ACK, ERROR = 0x1101, 0x1102, 0x1103, 0x1104, 0x1105

def read_exact(stream, size):
    output = bytearray()
    while len(output) < size:
        block = stream.read(size - len(output))
        if not block:
            raise EOFError
        output.extend(block)
    return bytes(output)

def send(kind, payload, request_id):
    sys.stdout.buffer.write(struct.pack("<IIQ", kind, len(payload), request_id) + payload)
    sys.stdout.buffer.flush()

active = {}
while True:
    header = sys.stdin.buffer.read(16)
    if not header:
        break
    if len(header) != 16:
        break
    kind, size, request_id = struct.unpack("<IIQ", header)
    payload = read_exact(sys.stdin.buffer, size) if size else b""
    if kind == BEGIN:
        max_tokens, temperature = struct.unpack_from("<If", payload)
        prompt = payload[8:]
        if prompt.startswith(b"slow"):
            time.sleep(0.5)
        ready_id = request_id + 1 if prompt.startswith(b"bad-id") else request_id
        send(READY, struct.pack("<II", max(1, len(prompt.split())), 0), ready_id)
        active[request_id] = (
            max_tokens,
            [b"hello", b" ", b"world"][:max_tokens],
            prompt.startswith(b"eos"),
        )
    elif kind == NEXT:
        remaining, tokens, eos = active[request_id]
        if eos:
            send(END, b"", request_id)
            del active[request_id]
        elif tokens:
            send(TOKEN, tokens.pop(0), request_id)
        else:
            send(END, b"", request_id)
            del active[request_id]
    elif kind == CANCEL:
        active.pop(request_id, None)
        send(ACK, b"", request_id)
    else:
        send(ERROR, b"", request_id)
'''


def _source_evidence(data: bytes, source_id: str = "fixture:qwen-test"):
    """Construct the Structural-Vision SourceRef v1 wire record used by llm.asm preflight."""
    content_digest = hashlib.sha256(data).hexdigest()
    record = {
        "schema": "structural-vision.source-ref.v1",
        "source_id": source_id,
        "revision": f"sha256:{content_digest}",
        "content_digest": content_digest,
        "scope": "complete-object",
        "locator": {"path": "/fixture/model.gguf", "byte_length": len(data)},
        "provenance": {
            "adapter": "llm-asm.source-ref",
            "adapter_version": "1",
            "hash_algorithm": "sha256",
            "format_hint": "gguf-v3-by-magic",
        },
    }
    canonical = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return {
        "schema": "llm-asm.source-evidence.v1",
        "source_ref": record,
        "source_ref_digest": hashlib.sha256(
            b"structural-vision.source-ref.v1\x00" + canonical
        ).hexdigest(),
    }


def _u32(value):
    return struct.pack("<I", value)


def _u64(value):
    return struct.pack("<Q", value)


def _gguf_string(data: bytes):
    return _u64(len(data)) + data


def _gguf_test_model(architecture="qwen3"):
    """Minimal, directory-valid GGUF. It is not an executable language model."""
    metadata = (
        _gguf_string(b"general.architecture") + _u32(8) + _gguf_string(architecture.encode("ascii"))
        + _gguf_string(b"general.alignment") + _u32(4) + _u32(32)
    )
    tensors = (
        _gguf_string(b"model.norm.weight") + _u32(1) + _u64(4) + _u32(0) + _u64(0)
        + _gguf_string(b"blk.0.attn_q.weight") + _u32(2) + _u64(32) + _u64(2) + _u32(8) + _u64(32)
    )
    header = b"GGUF" + _u32(3) + _u64(2) + _u64(2) + metadata + tensors
    data_offset = (len(header) + 31) & ~31
    return header + bytes(data_offset - len(header)) + bytes(128)


def _fixture(tmp_path: Path, *, deterministic: bool = True, timeout: float = 2.0):
    root = tmp_path / "artifact"
    root.mkdir()
    model_bytes = _gguf_test_model()
    (root / "model.gguf").write_bytes(model_bytes)
    source_evidence = _source_evidence(model_bytes)
    engine = tmp_path / "fake-llm-engine"
    engine.write_text(FAKE_ENGINE, encoding="utf-8")
    engine.chmod(0o755)

    manifest = admit_computational_artifact_directory(
        root,
        artifact_id="model:test@1",
        artifact_kind="llm-model",
        metadata={
            "architecture": "test-fixture",
            "model_component": "model.gguf",
            "source_evidence": source_evidence,
        },
    )
    component = next(item for item in manifest.components if item.path == "model.gguf")
    ground = GGUFRepresentationGround.from_file(
        root / "model.gguf",
        expected_content_digest=component.content_digest,
        expected_size_bytes=component.size_bytes,
    )
    profile = ComputationalBackendProfile(
        backend_id="llm.asm.sm86.test",
        implementation_id=IMPLEMENTATION_ID,
        implementation_digest=llm_asm_engine_digest(engine),
        deterministic=deterministic,
        effect_mode="pure",
        device="fixture-gpu",
        substrates=("gpu",),
        runtime_versions={"engine_abi": "1", "fixture": "test"},
        configuration={
            "engine_abi": "v1",
            "adapter_digest": llm_asm_adapter_digest(),
            "model_component": "model.gguf",
            "gguf_representation_digest": ground.descriptor_digest,
            "supported_architectures": ("qwen3",),
            "supported_tensor_types": ("F32", "Q8_0"),
            "gpu_index": 0,
            "timeout_seconds": timeout,
            "max_new_tokens": 16,
        },
        max_input_bytes=8192,
        max_output_bytes=4096,
    )
    adapter = LlmAsmEngineAdapter(
        engine_executable=engine,
        model_component="model.gguf",
        gpu_index=0,
        timeout_seconds=timeout,
        max_new_tokens=16,
    )
    host = LocalComputationalHost(
        host_id="host-test-1",
        manifest=manifest,
        artifact_root=root,
        profile=profile,
        adapter=adapter,
    )
    return host, adapter, manifest, engine


def _request(manifest, *, prompt="hello model", request_id="request-1", workload_id="session-1", **options):
    return ComputationalHostRequest(
        request_id=request_id,
        artifact_manifest_digest=manifest.manifest_digest,
        operation="generate",
        input_value={"prompt": prompt, "max_new_tokens": 3, "temperature": 0.0} | options,
        logical_time=19,
        workload_id=workload_id,
    )


def test_structural_vision_source_ref_is_verified_and_bound_to_model_bytes(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    record = manifest.metadata["source_evidence"]["source_ref"]
    assert record["schema"] == "structural-vision.source-ref.v1"
    assert validate_source_evidence(
        manifest.metadata["source_evidence"],
        expected_content_digest=record["content_digest"],
        expected_size_bytes=record["locator"]["byte_length"],
    ) == manifest.metadata["source_evidence"]["source_ref_digest"]
    try:
        execution = host.execute(_request(manifest))
        assert execution.receipt.artifact_manifest_digest == manifest.manifest_digest
    finally:
        host.unload()


def test_source_ref_cannot_bind_another_model_component(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    evidence = manifest.metadata["source_evidence"]
    with pytest.raises(ComputationalBackendError, match="content digest differs"):
        validate_source_evidence(
            evidence,
            expected_content_digest=hashlib.sha256(b"different model").hexdigest(),
            expected_size_bytes=evidence["source_ref"]["locator"]["byte_length"],
        )
    host.unload()


def test_invalid_source_ref_digest_refuses_host_loading(tmp_path):
    host, adapter, manifest, _ = _fixture(tmp_path)
    metadata = dict(manifest.metadata)
    evidence = dict(metadata["source_evidence"])
    evidence["source_ref_digest"] = "0" * 64
    metadata["source_evidence"] = evidence
    bad_manifest = admit_computational_artifact_directory(
        tmp_path / "artifact",
        artifact_id="model:test@1",
        artifact_kind="llm-model",
        metadata=metadata,
    )
    bad_host = LocalComputationalHost(
        host_id="host-invalid-source",
        manifest=bad_manifest,
        artifact_root=tmp_path / "artifact",
        profile=host.profile,
        adapter=adapter,
    )
    with pytest.raises(ComputationalBackendError, match="backend adapter failed to load"):
        bad_host.load()
    bad_host.unload()


def test_engine_digest_is_the_executable_byte_identity(tmp_path):
    engine = tmp_path / "engine"
    engine.write_bytes(b"fixture-engine")
    engine.chmod(0o755)
    assert llm_asm_engine_digest(engine) == hashlib.sha256(b"fixture-engine").hexdigest()


def test_backend_profile_must_bind_the_exact_gguf_representation_digest(tmp_path):
    host, _, manifest, engine = _fixture(tmp_path)
    configuration = dict(host.profile.configuration)
    configuration["gguf_representation_digest"] = "0" * 64
    bad_profile = replace(host.profile, configuration=configuration)
    adapter = LlmAsmEngineAdapter(
        engine_executable=engine,
        model_component="model.gguf",
        gpu_index=0,
        timeout_seconds=2.0,
        max_new_tokens=16,
    )
    with pytest.raises(ComputationalBackendError, match="gguf_representation_digest"):
        adapter.load(manifest, tmp_path / "artifact", bad_profile)
    host.unload()


def test_backend_profile_must_declare_the_observed_architecture(tmp_path):
    host, _, manifest, engine = _fixture(tmp_path)
    configuration = dict(host.profile.configuration)
    configuration["supported_architectures"] = ("qwen35",)
    bad_profile = replace(host.profile, configuration=configuration)
    adapter = LlmAsmEngineAdapter(
        engine_executable=engine,
        model_component="model.gguf",
        gpu_index=0,
        timeout_seconds=2.0,
        max_new_tokens=16,
    )
    with pytest.raises(ComputationalBackendError, match="architecture 'qwen3'"):
        adapter.load(manifest, tmp_path / "artifact", bad_profile)
    host.unload()


def test_backend_profile_must_declare_every_observed_tensor_codec(tmp_path):
    host, _, manifest, engine = _fixture(tmp_path)
    configuration = dict(host.profile.configuration)
    configuration["supported_tensor_types"] = ("F32",)
    bad_profile = replace(host.profile, configuration=configuration)
    adapter = LlmAsmEngineAdapter(
        engine_executable=engine,
        model_component="model.gguf",
        gpu_index=0,
        timeout_seconds=2.0,
        max_new_tokens=16,
    )
    with pytest.raises(ComputationalBackendError, match="does not declare tensor types: Q8_0"):
        adapter.load(manifest, tmp_path / "artifact", bad_profile)
    host.unload()


def test_runnable_example_binds_representation_ground_and_emits_receipt(tmp_path):
    root = tmp_path / "example-artifact"
    root.mkdir()
    model = _gguf_test_model()
    (root / "model.gguf").write_bytes(model)
    evidence = tmp_path / "model.source-evidence.json"
    evidence.write_text(json.dumps(_source_evidence(model)), encoding="utf-8")
    engine = tmp_path / "example-engine"
    engine.write_text(FAKE_ENGINE, encoding="utf-8")
    engine.chmod(0o755)
    example = Path(__file__).resolve().parents[1] / "examples" / "llm_asm_ground_host.py"
    completed = subprocess.run(
        [
            sys.executable, str(example),
            "--engine", str(engine),
            "--artifact-root", str(root),
            "--model-component", "model.gguf",
            "--source-evidence-json", str(evidence),
            "--supports-architecture", "qwen3",
            "--supports-tensor-type", "F32",
            "--supports-tensor-type", "Q8_0",
            "--prompt", "hello model",
            "--max-new-tokens", "3",
            "--max-backend-tokens", "16",
        ],
        text=True,
        capture_output=True,
        timeout=8,
    )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    result = json.loads(completed.stdout)
    assert result["gguf_representation_ground"]["architecture"] == "qwen3"
    assert result["gguf_representation_ground"]["backend_admission"]["admitted"] is True
    assert result["output"]["text"] == "hello world"
    assert result["receipt"]["status"] == "EXECUTED"


def test_resident_engine_generates_and_returns_ecpu_receipt(tmp_path):
    host, adapter, manifest, _ = _fixture(tmp_path)
    try:
        first = host.execute(_request(manifest))
        second = host.execute(_request(manifest, request_id="request-2", prompt="follow up"))

        assert first.output["schema"] == "mailcpu.llm-asm-generation.v1"
        assert first.output["engine_abi"] == "v1"
        assert first.output["text"] == "hello world"
        assert first.output["generated_tokens"] == 3
        assert first.output["finish_reason"] == "token_limit"
        assert first.output["prompt_tokens"] == 2
        assert first.output["cached_prompt_tokens"] == 0
        assert first.receipt.status == "EXECUTED"
        assert first.receipt.artifact_manifest_digest == manifest.manifest_digest
        assert first.receipt.backend_fingerprint == host.profile.fingerprint
        assert first.receipt.receipt_digest != second.receipt.receipt_digest
        assert adapter.is_running
    finally:
        host.unload()
    assert not adapter.is_running


def test_end_of_sequence_is_distinct_from_token_limit(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    try:
        result = host.execute(_request(manifest, prompt="eos please"))
        assert result.output["text"] == ""
        assert result.output["generated_tokens"] == 0
        assert result.output["finish_reason"] == "eos"
    finally:
        host.unload()


def test_prompt_is_data_not_a_shell_command(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    marker = tmp_path / "should-not-exist"
    prompt = f"literal ; touch {marker}"
    try:
        result = host.execute(_request(manifest, prompt=prompt))
        assert result.output["text"] == "hello world"
        assert not marker.exists()
    finally:
        host.unload()


def test_workload_identity_cannot_change_inside_a_resident_host(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    try:
        host.execute(_request(manifest))
        with pytest.raises(ComputationalBackendError, match="one E-CPU workload_id"):
            host.execute(_request(manifest, request_id="request-2", workload_id="another-tenant"))
    finally:
        host.unload()


def test_deterministic_profile_refuses_sampling_temperature(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    try:
        with pytest.raises(ComputationalBackendError, match="greedy temperature 0"):
            host.execute(_request(manifest, temperature=0.7))
    finally:
        host.unload()


def test_sampling_profile_is_not_registered_as_replay_safe_virtual_layer_operator(tmp_path):
    host, _, _, _ = _fixture(tmp_path, deterministic=False)
    with pytest.raises(ComputationalBackendError, match="deterministic pure backend profile"):
        make_computational_host_operator(host, operator_id="llm.generate")
    host.unload()


def test_protocol_mismatch_breaks_the_host_until_explicit_reload(tmp_path):
    host, adapter, manifest, _ = _fixture(tmp_path)
    try:
        with pytest.raises(ComputationalBackendError, match="request_id"):
            host.execute(_request(manifest, prompt="bad-id now"))
        assert not adapter.is_running
        with pytest.raises(ComputationalBackendError, match="broken"):
            host.execute(_request(manifest, request_id="request-2"))
    finally:
        host.unload()


def test_engine_timeout_kills_the_desynchronized_process(tmp_path):
    host, adapter, manifest, _ = _fixture(tmp_path, timeout=0.1)
    try:
        with pytest.raises(ComputationalBackendError, match="timed out"):
            host.execute(_request(manifest, prompt="slow response"))
        assert not adapter.is_running
    finally:
        host.unload()


def test_toolchain_digest_must_match_backend_profile(tmp_path):
    host, _, manifest, _ = _fixture(tmp_path)
    bad_profile = ComputationalBackendProfile(
        backend_id="llm.asm.bad",
        implementation_id=IMPLEMENTATION_ID,
        implementation_digest="0" * 64,
        deterministic=True,
        effect_mode="pure",
        device="fixture-gpu",
        substrates=("gpu",),
        runtime_versions={"engine_abi": "1"},
        configuration={
            "engine_abi": "v1",
            "adapter_digest": llm_asm_adapter_digest(),
            "model_component": "model.gguf",
            "gpu_index": 0,
            "timeout_seconds": 2.0,
            "max_new_tokens": 16,
        },
    )
    adapter = LlmAsmEngineAdapter(
        engine_executable=tmp_path / "fake-llm-engine",
        model_component="model.gguf",
        gpu_index=0,
        timeout_seconds=2.0,
        max_new_tokens=16,
    )
    other = LocalComputationalHost(
        host_id="host-bad-profile",
        manifest=manifest,
        artifact_root=tmp_path / "artifact",
        profile=bad_profile,
        adapter=adapter,
    )
    with pytest.raises(ComputationalBackendError, match="backend adapter failed to load"):
        other.load()
    other.unload()
