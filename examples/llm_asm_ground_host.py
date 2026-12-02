"""Run llm.asm as a resident E-CPU computational realizer.

Example:
    python examples/llm_asm_ground_host.py \
      --engine /opt/llm.asm/00-engine/bin/qwen35 \
      --artifact-root /models/qwen35 \
      --model-component model.gguf \
      --supports-architecture qwen35moe \
      --supports-tensor-type F32 --supports-tensor-type Q8_0 \
      --prompt "Explain this state transition." \
      --max-new-tokens 64

A source-evidence wrapper produced by llm.asm's SourceRef preflight may be
attached with --source-evidence-json. It is content provenance, not a signature.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import platform
import sys

from mailcpu import (
    ComputationalBackendProfile,
    ComputationalHostRequest,
    LlmAsmEngineAdapter,
    LocalComputationalHost,
    admit_computational_artifact_directory,
    llm_asm_adapter_digest,
    llm_asm_engine_digest,
)
from mailcpu.gguf_model_ground import GGUFRepresentationGround
from mailcpu.llm_asm_host import IMPLEMENTATION_ID


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--engine", required=True, type=Path, help="static llm.asm Engine ABI v1 Linux executable")
    result.add_argument("--artifact-root", required=True, type=Path, help="directory containing the admitted model file")
    result.add_argument("--model-component", required=True, help="canonical relative GGUF path inside --artifact-root")
    result.add_argument("--source-evidence-json", type=Path, help="optional Structural-Vision SourceRef v1 wrapper")
    result.add_argument("--artifact-id", default="llm-asm:model@1")
    result.add_argument("--host-id", default="host-llm-asm-local")
    result.add_argument("--workload-id", default="llm-asm-session-1")
    result.add_argument("--request-id", default="llm-asm-request-1")
    result.add_argument("--logical-time", type=int, default=0, help="caller-supplied E-CPU logical coordinate; not wall time")
    result.add_argument("--gpu", type=int, default=0)
    result.add_argument("--device", default="nvidia-sm86", help="declared backend device profile, not hardware attestation")
    result.add_argument("--timeout-seconds", type=float, default=120.0)
    result.add_argument("--max-new-tokens", type=int, default=64)
    result.add_argument("--max-backend-tokens", type=int, default=4096)
    result.add_argument(
        "--supports-architecture",
        action="append",
        required=True,
        help="architecture names this exact backend profile declares it can realize (repeatable)",
    )
    result.add_argument(
        "--supports-tensor-type",
        action="append",
        required=True,
        help="GGML tensor type names this exact backend profile declares it can realize (repeatable)",
    )
    result.add_argument("--temperature", type=float, default=0.0)
    result.add_argument(
        "--deterministic",
        action="store_true",
        help="declare replay-safe only after independent repeated-run qualification for this exact engine/model/device profile",
    )
    result.add_argument("--prompt", required=True, help="already-rendered UTF-8 prompt; no chat template is inferred")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not 1 <= args.max_new_tokens <= args.max_backend_tokens <= 4096:
        parser().error("require 1 <= --max-new-tokens <= --max-backend-tokens <= 4096")
    if args.deterministic and args.temperature != 0:
        parser().error("--deterministic requires --temperature 0")
    if args.logical_time < 0:
        parser().error("--logical-time must be non-negative")

    try:
        component_name = args.model_component
        if (
            not component_name
            or "\\" in component_name
            or "\x00" in component_name
            or component_name.startswith("/")
        ):
            raise ValueError("model_component must be a non-empty relative POSIX path")
        relative = PurePosixPath(component_name)
        if (
            relative.is_absolute()
            or relative.as_posix() != component_name
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError("model_component must be a canonical non-traversing relative path")
        root = args.artifact_root.resolve(strict=True)
        model_path = root.joinpath(*relative.parts)
        if model_path.is_symlink() or not model_path.is_file():
            raise ValueError("model_component must be a non-symlink regular file")
        if not model_path.resolve(strict=True).is_relative_to(root):
            raise ValueError("model_component escapes the artifact root")

        source_evidence = None
        if args.source_evidence_json is not None:
            with args.source_evidence_json.open("r", encoding="utf-8") as stream:
                source_evidence = json.load(stream)

        metadata = {
            "model_component": component_name,
            "engine_abi": "v1",
        }
        if source_evidence is not None:
            metadata["source_evidence"] = source_evidence

        manifest = admit_computational_artifact_directory(
            root,
            artifact_id=args.artifact_id,
            artifact_kind="llm-model",
            metadata=metadata,
        )
        component = next(
            (item for item in manifest.components if item.path == component_name),
            None,
        )
        if component is None:
            raise ValueError("model_component is absent from the admitted artifact manifest")
        ground = GGUFRepresentationGround.from_file(
            model_path,
            expected_content_digest=component.content_digest,
            expected_size_bytes=component.size_bytes,
        )
        ground_admission = ground.admission_report(
            supported_architectures=tuple(args.supports_architecture),
            supported_tensor_types=tuple(args.supports_tensor_type),
        )
        if not ground_admission["admitted"]:
            raise ValueError("GGUF representation is not admitted: " + "; ".join(ground_admission["reasons"]))

        engine_digest = llm_asm_engine_digest(args.engine)
        adapter_digest = llm_asm_adapter_digest()

        profile = ComputationalBackendProfile(
            backend_id=f"llm.asm.{args.device}",
            implementation_id=IMPLEMENTATION_ID,
            implementation_digest=engine_digest,
            deterministic=args.deterministic,
            effect_mode="pure",
            device=args.device,
            substrates=("gpu",),
            runtime_versions={
                "engine_abi": "1",
                "python": platform.python_version(),
            },
            configuration={
                "engine_abi": "v1",
                "adapter_digest": adapter_digest,
                "model_component": component_name,
                "gguf_representation_digest": ground.descriptor_digest,
                "supported_architectures": tuple(args.supports_architecture),
                "supported_tensor_types": tuple(args.supports_tensor_type),
                "gpu_index": args.gpu,
                "timeout_seconds": args.timeout_seconds,
                "max_new_tokens": args.max_backend_tokens,
            },
            max_input_bytes=200_000,
            max_output_bytes=18 * 1024 * 1024,
        )
        adapter = LlmAsmEngineAdapter(
            engine_executable=args.engine,
            model_component=component_name,
            gpu_index=args.gpu,
            timeout_seconds=args.timeout_seconds,
            max_new_tokens=args.max_backend_tokens,
        )
        host = LocalComputationalHost(
            host_id=args.host_id,
            manifest=manifest,
            artifact_root=root,
            profile=profile,
            adapter=adapter,
        )
        request = ComputationalHostRequest(
            request_id=args.request_id,
            artifact_manifest_digest=manifest.manifest_digest,
            operation="generate",
            input_value={
                "prompt": args.prompt,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
            },
            logical_time=args.logical_time,
            workload_id=args.workload_id,
        )
        try:
            execution = host.execute(request)
        finally:
            host.unload()

        print(json.dumps({
            "artifact_manifest_digest": manifest.manifest_digest,
            "backend_fingerprint": profile.fingerprint,
            "gguf_representation_ground": {
                "descriptor_digest": ground.descriptor_digest,
                "architecture": ground.architecture,
                "gguf_version": ground.gguf_version,
                "byte_order": ground.byte_order,
                "tensor_count": len(ground.tensors),
                "known_tensor_types": list(ground.known_tensor_types),
                "unknown_tensor_types": list(ground.unknown_tensor_types),
                "backend_admission": ground_admission,
                "semantic_model_ground_admitted": False,
                "weights_fully_verified": False,
            },
            "output": execution.output,
            "receipt": execution.receipt.to_dict(),
            "elapsed_ns": execution.elapsed_ns,
            "evidence_scope": (
                "declared-deterministic-profile"
                if args.deterministic
                else "single-execution-observation; determinism-not-claimed"
            ),
            "limitations": [
                "EXECUTED receipt is not a durable commit or model-correctness proof",
                "engine K/V and recurrent state are not checkpointed or migrated",
            ],
        }, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except Exception as exc:
        print(f"llm.asm E-CPU host: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
