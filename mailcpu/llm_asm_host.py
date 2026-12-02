"""E-CPU host adapter for the resident llm.asm Engine ABI v1.

The NASM executable is a local realizer. E-CPU retains artifact identity,
backend admission, workload ownership, logical time, and execution receipts.
This module intentionally does not claim model-output correctness or durable
KV/session recovery.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import selectors
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Mapping

from .computational_host import (
    ComputationalArtifactManifest,
    ComputationalBackendError,
    ComputationalBackendProfile,
    ComputationalHostRequest,
)
from .gguf_model_ground import (
    GGUFGroundRefused,
    GGUFRepresentationGround,
    file_stat_signature,
)

# Wire contract from llm.asm 00-engine/runtime/http-server/engine_abi.inc.
ABI_HEADER_BYTES = 16
ABI_BEGIN = 0x1001
ABI_NEXT = 0x1002
ABI_CANCEL = 0x1003
ABI_READY = 0x1101
ABI_TOKEN = 0x1102
ABI_END = 0x1103
ABI_ACK = 0x1104
ABI_ERROR = 0x1105
ABI_MAX_PROMPT_BYTES = 131_072
ABI_MAX_TOKEN_PIECE_BYTES = 4_096
ABI_SCHEMA = "llm.asm.engine-abi.v1"
ADAPTER_SCHEMA = "mailcpu.llm-asm-host-adapter.v1"
IMPLEMENTATION_ID = "llm.asm.engine-abi.v1"
_STDERR_TAIL_BYTES = 16_384


class _RecoverableEngineRefusal(ComputationalBackendError):
    """The engine rejected one request but remains synchronized and usable."""


class _EngineProtocolError(ComputationalBackendError):
    """The engine violated the framed protocol; the resident process is no longer trusted."""


def _sha256_file(path: Path) -> tuple[str, int, tuple[int, int, int, int, int]]:
    """Hash one regular file without following a symlink."""
    if path.is_symlink():
        raise ComputationalBackendError("engine and model paths must not be symlinks")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ComputationalBackendError(f"cannot open file for identity verification: {path}") from exc
    digest = hashlib.sha256()
    size = 0
    owned_fd: int | None = fd
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ComputationalBackendError(f"identity input is not a regular file: {path}")
        with os.fdopen(fd, "rb", closefd=True) as stream:
            owned_fd = None
            while block := stream.read(1024 * 1024):
                digest.update(block)
                size += len(block)
            after = os.fstat(stream.fileno())
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ComputationalBackendError(f"file changed while its identity was computed: {path}")
        if size != info.st_size:
            raise ComputationalBackendError(f"file size changed while its identity was computed: {path}")
    finally:
        if owned_fd is not None:
            os.close(owned_fd)
    return digest.hexdigest(), size, file_stat_signature(after)


def validate_source_evidence(
    source_evidence: Mapping[str, Any] | None,
    *,
    expected_content_digest: str,
    expected_size_bytes: int,
) -> str | None:
    """Verify optional llm.asm SourceRef wrapper against one admitted model file.

    The wire contract is Structural-Vision SourceRef v1. This validates the
    canonical record digest and its content/length binding; it does not
    authenticate provenance, origin, or claims made by the source recorder.
    """
    if source_evidence is None:
        return None
    if not isinstance(source_evidence, Mapping) or set(source_evidence) != {
        "schema", "source_ref", "source_ref_digest"
    }:
        raise ComputationalBackendError("source_evidence wrapper fields are invalid")
    if source_evidence.get("schema") != "llm-asm.source-evidence.v1":
        raise ComputationalBackendError("unsupported llm.asm source-evidence wrapper schema")
    record = source_evidence.get("source_ref")
    if not isinstance(record, Mapping) or set(record) != {
        "schema", "source_id", "revision", "content_digest", "scope", "locator", "provenance"
    }:
        raise ComputationalBackendError("Structural-Vision SourceRef v1 fields are invalid")
    source_schema = "structural-vision.source-ref.v1"
    if record.get("schema") != source_schema:
        raise ComputationalBackendError("source evidence does not contain Structural-Vision SourceRef v1")
    if record.get("scope") != "complete-object":
        raise ComputationalBackendError("llm.asm model source evidence must declare complete-object scope")
    if record.get("content_digest") != expected_content_digest:
        raise ComputationalBackendError("SourceRef content digest differs from admitted model component bytes")
    locator = record.get("locator")
    if not isinstance(locator, Mapping):
        raise ComputationalBackendError("SourceRef locator must be an object")
    length = locator.get("byte_length")
    if type(length) is not int or length != expected_size_bytes:
        raise ComputationalBackendError("SourceRef byte_length differs from admitted model component size")
    if not isinstance(record.get("source_id"), str) or not record["source_id"].strip():
        raise ComputationalBackendError("SourceRef source_id is invalid")
    if not isinstance(record.get("revision"), str) or not record["revision"].strip():
        raise ComputationalBackendError("SourceRef revision is invalid")
    if not isinstance(record.get("provenance"), Mapping):
        raise ComputationalBackendError("SourceRef provenance must be an object")
    try:
        canonical = json.dumps(
            dict(record),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ComputationalBackendError("SourceRef cannot be represented as canonical JSON") from exc
    actual = hashlib.sha256(source_schema.encode("utf-8") + b"\x00" + canonical).hexdigest()
    if source_evidence.get("source_ref_digest") != actual:
        raise ComputationalBackendError("Structural-Vision SourceRef domain-separated digest mismatch")
    return actual


def llm_asm_adapter_digest() -> str:
    """Return the exact E-CPU adapter source digest for backend-profile binding.

    This records the adapter implementation bytes, not a signed package identity
    or proof that the source was reviewed or safely installed.
    """
    digest, _, _ = _sha256_file(Path(__file__))
    return digest


def llm_asm_engine_digest(engine_executable: str | os.PathLike[str]) -> str:
    """Return the exact SHA-256 that belongs in ComputationalBackendProfile.

    The digest identifies the executable bytes. It is not a signature, device
    attestation, or proof that the binary implements every claimed operation.
    """
    path = Path(engine_executable).expanduser()
    digest, _, _ = _sha256_file(path)
    if not os.access(path, os.X_OK):
        raise ComputationalBackendError("llm.asm engine executable does not have execute permission")
    return digest


def _relative_component(value: str) -> str:
    """Require a normalized non-traversing POSIX path inside the admitted artifact."""
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or "\x00" in value
        or value.startswith("/")
    ):
        raise ComputationalBackendError("model_component must be a relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or any(p in {"", ".", ".."} for p in path.parts):
        raise ComputationalBackendError("model_component is not a canonical relative path")
    return value


class LlmAsmEngineAdapter:
    """Trusted E-CPU adapter for one model artifact and one llm.asm engine process.

    One adapter instance owns one engine process and is intended to be bound to
    one E-CPU workload/session. Calls are serialized. A different workload_id
    is refused until the host is unloaded and created again, preventing a
    resident engine's prefix/KV state from being silently shared across E-CPU
    workload identities.
    """

    def __init__(
        self,
        *,
        engine_executable: str | os.PathLike[str],
        model_component: str,
        gpu_index: int = 0,
        timeout_seconds: float = 120.0,
        max_new_tokens: int = 1024,
    ) -> None:
        self.engine_executable = Path(engine_executable).expanduser()
        self.model_component = _relative_component(model_component)
        if type(gpu_index) is not int or not 0 <= gpu_index <= 63:
            raise ComputationalBackendError("gpu_index must be an integer in [0, 63]")
        if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or not 0.1 <= timeout_seconds <= 3600:
            raise ComputationalBackendError("timeout_seconds must be finite and in [0.1, 3600]")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 4096:
            raise ComputationalBackendError("max_new_tokens must be an integer in [1, 4096]")
        self.gpu_index = gpu_index
        self.timeout_seconds = float(timeout_seconds)
        self.max_new_tokens = max_new_tokens

        self._root: Path | None = None
        self._model_path: Path | None = None
        self._profile: ComputationalBackendProfile | None = None
        self._ground: GGUFRepresentationGround | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._loaded = False
        self._broken = False
        self._wire_request_id = 0
        self._workload_id: str | None = None
        self._lock = threading.RLock()
        self._stderr_lock = threading.Lock()
        self._stderr_tail = bytearray()
        self._stderr_thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        """Whether the resident engine process is currently alive."""
        with self._lock:
            return self._process is not None and self._process.poll() is None and not self._broken

    def load(
        self,
        manifest: ComputationalArtifactManifest,
        artifact_root: Path,
        profile: ComputationalBackendProfile,
    ) -> None:
        """Verify the model/tool identities and start one resident Engine ABI process."""
        with self._lock:
            if self._loaded:
                return
            if sys.platform != "linux" or os.uname().machine not in {"x86_64", "amd64"}:
                raise ComputationalBackendError("the current llm.asm adapter requires Linux x86-64")
            if not isinstance(manifest, ComputationalArtifactManifest):
                raise TypeError("manifest must be a ComputationalArtifactManifest")
            if not isinstance(profile, ComputationalBackendProfile):
                raise TypeError("profile must be a ComputationalBackendProfile")
            if IMPLEMENTATION_ID != profile.implementation_id:
                raise ComputationalBackendError(f"implementation_id must be {IMPLEMENTATION_ID}")
            if "gpu" not in profile.substrates:
                raise ComputationalBackendError("llm.asm SM86 engines require a declared gpu substrate")
            if profile.effect_mode != "pure":
                raise ComputationalBackendError("llm.asm inference is exposed as a pure computation")
            configuration = profile.configuration
            expected = {
                "engine_abi": "v1",
                "adapter_digest": llm_asm_adapter_digest(),
                "model_component": self.model_component,
                "gpu_index": self.gpu_index,
                "timeout_seconds": self.timeout_seconds,
                "max_new_tokens": self.max_new_tokens,
            }
            for key, value in expected.items():
                if configuration.get(key) != value:
                    raise ComputationalBackendError(f"backend profile configuration must bind {key}={value!r}")

            root = Path(artifact_root)
            if root.is_symlink() or not root.is_dir():
                raise ComputationalBackendError("artifact_root must be an existing non-symlink directory")
            root = root.resolve(strict=True)
            component = next((item for item in manifest.components if item.path == self.model_component), None)
            if component is None:
                raise ComputationalBackendError("model_component is absent from the admitted artifact manifest")
            model_path = root.joinpath(*PurePosixPath(self.model_component).parts)
            if model_path.is_symlink() or not model_path.is_file():
                raise ComputationalBackendError("model_component must resolve to a regular file")
            if not model_path.resolve(strict=True).is_relative_to(root):
                raise ComputationalBackendError("model_component escapes the admitted artifact root")
            model_digest, model_size, model_signature = _sha256_file(model_path)
            if model_digest != component.content_digest or model_size != component.size_bytes:
                raise ComputationalBackendError("model_component bytes differ from the admitted artifact manifest")

            if self.engine_executable.is_symlink():
                raise ComputationalBackendError("engine_executable must not be a symlink")
            validate_source_evidence(
                manifest.metadata.get("source_evidence"),
                expected_content_digest=component.content_digest,
                expected_size_bytes=component.size_bytes,
            )

            try:
                ground = GGUFRepresentationGround.from_file(
                    model_path,
                    expected_content_digest=model_digest,
                    expected_size_bytes=model_size,
                    expected_stat_signature=model_signature,
                )
            except GGUFGroundRefused as exc:
                raise ComputationalBackendError(f"GGUF representation Ground refused model: {exc}") from exc

            architectures_raw = configuration.get("supported_architectures")
            tensor_types_raw = configuration.get("supported_tensor_types")
            if not isinstance(architectures_raw, (tuple, list)) or not architectures_raw:
                raise ComputationalBackendError("backend profile must declare supported_architectures")
            if not isinstance(tensor_types_raw, (tuple, list)) or not tensor_types_raw:
                raise ComputationalBackendError("backend profile must declare supported_tensor_types")
            architectures = tuple(architectures_raw)
            tensor_types = tuple(tensor_types_raw)
            if (
                any(type(name) is not str or not name for name in architectures)
                or len(set(architectures)) != len(architectures)
            ):
                raise ComputationalBackendError("supported_architectures must contain unique non-empty names")
            if (
                any(type(name) is not str or not name for name in tensor_types)
                or len(set(tensor_types)) != len(tensor_types)
            ):
                raise ComputationalBackendError("supported_tensor_types must contain unique non-empty names")
            report = ground.admission_report(
                supported_architectures=architectures,
                supported_tensor_types=tensor_types,
            )
            if not report["admitted"]:
                raise ComputationalBackendError(
                    "GGUF representation is not admitted by this backend profile: "
                    + "; ".join(report["reasons"])
                )
            ground_binding = {
                "gguf_representation_digest": ground.descriptor_digest,
                "supported_architectures": architectures,
                "supported_tensor_types": tensor_types,
            }
            for key, value in ground_binding.items():
                if configuration.get(key) != value:
                    raise ComputationalBackendError(
                        f"backend profile configuration must bind {key}={value!r}"
                    )

            engine_path = self.engine_executable.resolve(strict=True)
            engine_digest = llm_asm_engine_digest(self.engine_executable)
            if engine_digest != profile.implementation_digest:
                raise ComputationalBackendError("engine executable digest differs from backend profile implementation_digest")

            argv = [
                str(engine_path),
                "-m",
                str(model_path),
                "--gpu",
                str(self.gpu_index),
                "--serve-abi",
            ]
            environment = {
                "PATH": os.defpath,
                "LANG": "C",
                "LC_ALL": "C",
            }
            try:
                process = subprocess.Popen(
                    argv,
                    cwd=root,
                    env=environment,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                    close_fds=True,
                    start_new_session=True,
                )
            except OSError as exc:
                raise ComputationalBackendError("could not start the llm.asm Engine ABI process") from exc
            if process.stdin is None or process.stdout is None or process.stderr is None:
                process.kill()
                raise ComputationalBackendError("llm.asm Engine ABI pipes were not created")
            try:
                os.set_blocking(process.stdin.fileno(), False)
                os.set_blocking(process.stdout.fileno(), False)
            except OSError:
                process.kill()
                raise ComputationalBackendError("could not configure nonblocking Engine ABI pipes")

            self._stderr_tail.clear()
            self._root = root
            self._model_path = model_path
            self._profile = profile
            self._ground = ground
            self._process = process
            self._loaded = True
            self._broken = False
            self._wire_request_id = 0
            self._workload_id = None
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(process.stderr,),
                name="llm-asm-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

    def _drain_stderr(self, stream: Any) -> None:
        """Continuously drain diagnostics into a bounded tail to avoid pipe deadlock."""
        try:
            fd = stream.fileno()
            while True:
                block = os.read(fd, 4096)
                if not block:
                    return
                with self._stderr_lock:
                    self._stderr_tail.extend(block)
                    excess = len(self._stderr_tail) - _STDERR_TAIL_BYTES
                    if excess > 0:
                        del self._stderr_tail[:excess]
        except OSError:
            return

    def _diagnostics(self) -> str:
        with self._stderr_lock:
            raw = bytes(self._stderr_tail[-4096:])
        return raw.decode("utf-8", errors="replace").strip()

    def _require_process(self) -> subprocess.Popen[bytes]:
        process = self._process
        if not self._loaded or process is None:
            raise ComputationalBackendError("llm.asm Engine ABI adapter is not loaded")
        if self._broken:
            raise ComputationalBackendError("llm.asm Engine ABI process is broken; unload and reload the E-CPU host")
        if process.poll() is not None:
            self._broken = True
            raise ComputationalBackendError(
                f"llm.asm Engine ABI process exited with status {process.returncode}: {self._diagnostics()}"
            )
        return process

    @staticmethod
    def _write_all(fd: int, payload: bytes, deadline: float, process: subprocess.Popen[bytes]) -> None:
        offset = 0
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_WRITE)
            while offset < len(payload):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out writing an Engine ABI frame")
                if process.poll() is not None:
                    raise BrokenPipeError(f"engine exited with status {process.returncode}")
                if not selector.select(remaining):
                    raise TimeoutError("timed out waiting for Engine ABI stdin")
                try:
                    count = os.write(fd, payload[offset:])
                except BlockingIOError:
                    continue
                if count <= 0:
                    raise BrokenPipeError("Engine ABI stdin closed during frame write")
                offset += count

    @staticmethod
    def _read_exact(fd: int, length: int, deadline: float, process: subprocess.Popen[bytes]) -> bytes:
        chunks = bytearray()
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_READ)
            while len(chunks) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out reading an Engine ABI frame")
                if process.poll() is not None:
                    raise EOFError(f"engine exited with status {process.returncode}")
                if not selector.select(remaining):
                    raise TimeoutError("timed out waiting for Engine ABI stdout")
                try:
                    block = os.read(fd, length - len(chunks))
                except BlockingIOError:
                    continue
                if not block:
                    raise EOFError("Engine ABI stdout closed before the frame was complete")
                chunks.extend(block)
        return bytes(chunks)

    def _send_frame(
        self,
        process: subprocess.Popen[bytes],
        kind: int,
        payload: bytes,
        request_id: int,
        deadline: float,
    ) -> None:
        if process.stdin is None:
            raise BrokenPipeError("Engine ABI stdin is unavailable")
        frame = struct.pack("<IIQ", kind, len(payload), request_id) + payload
        self._write_all(process.stdin.fileno(), frame, deadline, process)

    def _receive_frame(
        self,
        process: subprocess.Popen[bytes],
        request_id: int,
        deadline: float,
    ) -> tuple[int, bytes]:
        if process.stdout is None:
            raise EOFError("Engine ABI stdout is unavailable")
        fd = process.stdout.fileno()
        header = self._read_exact(fd, ABI_HEADER_BYTES, deadline, process)
        kind, payload_size, returned_id = struct.unpack("<IIQ", header)
        if returned_id != request_id:
            raise _EngineProtocolError("Engine ABI response request_id does not match the active request")
        maximum = ABI_MAX_TOKEN_PIECE_BYTES if kind == ABI_TOKEN else 8
        if payload_size > maximum:
            raise _EngineProtocolError("Engine ABI response payload exceeds its declared frame limit")
        payload = self._read_exact(fd, payload_size, deadline, process) if payload_size else b""
        if kind in {ABI_END, ABI_ACK, ABI_ERROR} and payload:
            raise _EngineProtocolError("Engine ABI control response must have an empty payload")
        if kind == ABI_READY and len(payload) != 8:
            raise _EngineProtocolError("Engine ABI READY must contain prompt and cached token counts")
        if kind == ABI_TOKEN and not payload:
            raise _EngineProtocolError("Engine ABI TOKEN must contain at least one byte")
        return kind, payload

    def _break_process(self) -> None:
        """Mark a protocol/transport failure terminal for this adapter instance."""
        self._broken = True
        process = self._process
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except OSError:
                process.terminate()
            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    process.kill()
                process.wait(timeout=1.0)

    def execute(self, request: ComputationalHostRequest) -> dict[str, object]:
        """Generate one response through the resident engine and return bounded execution evidence."""
        if not isinstance(request, ComputationalHostRequest):
            raise TypeError("request must be a ComputationalHostRequest")
        with self._lock:
            process = self._require_process()
            if request.operation != "generate":
                raise ComputationalBackendError("supported llm.asm operation is exactly 'generate'")
            if not isinstance(request.input_value, Mapping) or set(request.input_value) - {
                "prompt", "max_new_tokens", "temperature"
            }:
                raise ComputationalBackendError("generate input fields must be prompt, max_new_tokens, and optional temperature")
            supplied = request.input_value
            prompt = supplied.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise ComputationalBackendError("prompt must be non-empty UTF-8 text")
            if "\x00" in prompt:
                raise ComputationalBackendError("prompt must not contain NUL bytes")
            prompt_bytes = prompt.encode("utf-8", errors="strict")
            if len(prompt_bytes) > ABI_MAX_PROMPT_BYTES:
                raise ComputationalBackendError(f"prompt exceeds Engine ABI v1 limit of {ABI_MAX_PROMPT_BYTES} bytes")

            max_tokens = supplied.get("max_new_tokens", 32)
            if type(max_tokens) is not int or not 1 <= max_tokens <= self.max_new_tokens:
                raise ComputationalBackendError(f"max_new_tokens must be an integer in [1, {self.max_new_tokens}]")
            temperature = supplied.get("temperature", 0.0)
            if type(temperature) not in (int, float) or not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
                raise ComputationalBackendError("temperature must be a finite number in [0, 2]")
            assert self._profile is not None
            if self._profile.deterministic and float(temperature) != 0.0:
                raise ComputationalBackendError("a deterministic backend profile requires greedy temperature 0")

            if self._workload_id is None:
                self._workload_id = request.workload_id
            elif request.workload_id != self._workload_id:
                raise ComputationalBackendError(
                    "one resident llm.asm process is bound to one E-CPU workload_id; create another host for another workload"
                )

            self._wire_request_id += 1
            if self._wire_request_id > 0xFFFFFFFFFFFFFFFF:
                self._break_process()
                raise ComputationalBackendError("Engine ABI request identifier space exhausted")
            wire_id = self._wire_request_id
            deadline = time.monotonic() + self.timeout_seconds
            begin = struct.pack("<If", max_tokens, float(temperature)) + prompt_bytes

            try:
                self._send_frame(process, ABI_BEGIN, begin, wire_id, deadline)
                kind, ready = self._receive_frame(process, wire_id, deadline)
                if kind == ABI_ERROR:
                    raise _RecoverableEngineRefusal("llm.asm refused BEGIN request: " + self._diagnostics())
                if kind != ABI_READY:
                    raise ComputationalBackendError(f"expected ABI_READY, received frame kind {kind:#x}")
                prompt_tokens, cached_tokens = struct.unpack("<II", ready)
                if prompt_tokens == 0 or cached_tokens > prompt_tokens:
                    raise ComputationalBackendError("Engine ABI READY returned invalid token counts")

                generated = bytearray()
                token_count = 0
                finish_reason = "token_limit"
                max_text_bytes = max(0, self._profile.max_output_bytes - 512)
                ended = False
                for _ in range(max_tokens):
                    self._send_frame(process, ABI_NEXT, b"", wire_id, deadline)
                    kind, piece = self._receive_frame(process, wire_id, deadline)
                    if kind == ABI_END:
                        finish_reason = "eos"
                        ended = True
                        break
                    if kind == ABI_ERROR:
                        raise _RecoverableEngineRefusal("llm.asm refused NEXT request: " + self._diagnostics())
                    if kind != ABI_TOKEN:
                        raise ComputationalBackendError(f"expected ABI_TOKEN or ABI_END, received frame kind {kind:#x}")
                    generated.extend(piece)
                    token_count += 1
                    if len(generated) > max_text_bytes:
                        self._send_frame(process, ABI_CANCEL, b"", wire_id, deadline)
                        cancel_kind, _ = self._receive_frame(process, wire_id, deadline)
                        if cancel_kind != ABI_ACK:
                            raise _EngineProtocolError("llm.asm did not acknowledge output-limit cancellation")
                        raise ComputationalBackendError("generated text exceeds backend max_output_bytes")

                if not ended:
                    self._send_frame(process, ABI_CANCEL, b"", wire_id, deadline)
                    cancel_kind, _ = self._receive_frame(process, wire_id, deadline)
                    if cancel_kind != ABI_ACK:
                        raise _EngineProtocolError("llm.asm did not acknowledge token-limit cancellation")

                text = generated.decode("utf-8", errors="strict")
                return {
                    "schema": "mailcpu.llm-asm-generation.v1",
                    "engine_abi": "v1",
                    "model_component": self.model_component,
                    "gguf_representation_digest": self._ground.descriptor_digest if self._ground else None,
                    "model_architecture": self._ground.architecture if self._ground else None,
                    "tensor_types": list(self._ground.known_tensor_types) if self._ground else [],
                    "gpu_index": self.gpu_index,
                    "prompt_tokens": prompt_tokens,
                    "cached_prompt_tokens": cached_tokens,
                    "generated_tokens": token_count,
                    "finish_reason": finish_reason,
                    "text": text,
                    "sampling_temperature": float(temperature),
                    "deterministic_profile": self._profile.deterministic,
                    "state_scope": "resident-host-process",
                }
            except _RecoverableEngineRefusal:
                # ABI_ERROR closes the current context but leaves the command
                # stream synchronized for another BEGIN.
                raise
            except ComputationalBackendError:
                self._break_process()
                raise
            except (OSError, EOFError, TimeoutError, selectors.SelectorError, UnicodeDecodeError, struct.error) as exc:
                self._break_process()
                raise ComputationalBackendError(
                    f"llm.asm Engine ABI transport failed: {exc}; {self._diagnostics()}"
                ) from exc

    def unload(self) -> None:
        """Close stdin for clean ABI shutdown, then terminate any unresponsive child."""
        with self._lock:
            process = self._process
            if process is None:
                self._loaded = False
                self._broken = False
                self._workload_id = None
                return
            try:
                if process.poll() is None and process.stdin is not None:
                    process.stdin.close()
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except OSError:
                        process.terminate()
                    try:
                        process.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except OSError:
                            process.kill()
                        process.wait(timeout=1.0)
            finally:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                if self._stderr_thread is not None:
                    self._stderr_thread.join(timeout=1.0)
                self._process = None
                self._stderr_thread = None
                self._loaded = False
                self._broken = False
                self._workload_id = None
                self._root = None
                self._model_path = None
                self._profile = None
                self._ground = None
