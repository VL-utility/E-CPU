# llm.asm as an E-CPU realizer

**Status: first host adapter implementation.** This composes E-CPU's existing M2 LocalComputationalHost with the resident llm.asm Engine ABI v1. The E-CPU host admits and identifies the artifact/backend/request/result; the NASM engine is the local realizer of one bounded generation operation.

This is not a replacement for E-CPU's Ground, admission, or recovery architecture. It is one concrete backend that the general host contract can operate.

## 1. Division of responsibility

| E-CPU owns | llm.asm owns |
| --- | --- |
| Composite model-artifact manifest and component digests | Reading the admitted model format and its architecture-specific tensor layout |
| Optional Structural-Vision SourceRef v1 evidence binding | Tokenization, prefill, decode, GPU kernels, sampling, and token byte production |
| Backend identity: adapter source digest, engine executable digest, profile, declared device, and resource bounds | Resident process, model memory, GPU allocations, internal KV/cache state |
| Typed operation, workload identity, logical-time coordinate, and request digest | Engine ABI v1 BEGIN, NEXT, and CANCEL state machine |
| Result bytes, canonical output digest, and EXECUTED receipt | The produced token stream |

The physical GPU and engine are not promoted into E-CPU's semantic authority. The adapter itself is neither a capability broker nor an OS sandbox: direct LocalComputationalHost calls are trusted receiver-local operations under the caller's OS permissions. The engine cannot grant E-CPU capabilities or commit its own result into the E-CPU Hypervisor ledger. Deployments that require Hypervisor authorization must route calls through the existing receiver-controlled TransitComputationalHost/Virtual Layer path.

## 2. Engine ABI v1 binding

The adapter speaks the existing 16-byte little-endian frame header:

~~~text
u32 kind | u32 payload_length | u64 request_id
~~~

It supports these commands and replies:

| Frame | Meaning |
| --- | --- |
| BEGIN (0x1001) | u32 max_tokens, f32 temperature, rendered UTF-8 prompt |
| NEXT (0x1002) | Advance one decode step |
| CANCEL (0x1003) | Close the current generation context |
| READY (0x1101) | Actual prompt-token and cached-token counts |
| TOKEN (0x1102) | Raw bytes for one token (UTF-8 may span frames) |
| END (0x1103) | Model EOS |
| ACK (0x1104) | Cancellation acknowledged |
| ERROR (0x1105) | Recoverable request refusal |

The process is started once at host load with:

~~~sh
ENGINE -m MODEL --gpu INDEX --serve-abi
~~~

The adapter sends a new BEGIN for each generate operation, reads READY, requests one token per NEXT, and sends CANCEL after its token ceiling. It concatenates token pieces before UTF-8 decoding. The process remains resident between operations, so model weights are not reloaded for every request.

The input prompt is sent as **already-rendered UTF-8**. Engine ABI v1 does not carry a chat-template identity, system/user role structure, stop-sequence list, or tokenizer identity. A caller requiring ChatML/Llama/etc. must construct the exact prompt representation before submitting it. The adapter does not guess a template from a filename.

## 3. Install/use from a local checkout

Build the Linux engines in the llm.asm-vl checkout:

~~~sh
make -C 00-engine linux-engine
~~~

Choose the resident executable matching the model family (for example, qwen35 for Qwen3.5, or asm-llm-gpu for the dense families supported by that backend). The current resident E-CPU adapter accepts **single-file GGUF v2/v3 only**; ASMBIN and split-shard models are not yet executable by this path. E-CPU now has a separate [GMS-001 multi-file preflight](GGUF_MODEL_SET_PREFLIGHT_GMS001.md) for explicit dense-Qwen3 shard sets. It verifies every component against the composite manifest, rebuilds GGR-001 and Q3SG-001, and requires the backend profile to bind those identities. This preflight does not start the resident process or grant permission to pass only shard zero; the native engine still needs the GMS-001 multi-map loader. Check a single-file model with the engine's CPU inspector:

~~~sh
00-engine/bin/llm-asm inspect /models/model.gguf
~~~

Copy the model into an artifact directory controlled by the E-CPU host. Optionally, create a SourceRef v1 wrapper with the llm.asm source preflight:

~~~sh
python 00-engine/tools/source_ref.py /path/to/model.gguf --source-id model:qwen3:local > model.source-evidence.json
~~~

The E-CPU single-file adapter verifies that this SourceRef has the expected schema, its domain-separated digest matches, its scope is complete-object, and its SHA-256/byte length match the admitted model component. This is a content/provenance record, not origin authentication. The evidence can be attached to the composite manifest metadata under source_evidence; E-CPU's composite manifest then binds it along with the artifact files. For GMS-001, a multi-file artifact must not reuse one `source_evidence` record for all shards. Optional per-file records belong in `source_evidence_by_component`, keyed by exact component path and bound inside the composite manifest.

Run the complete example from an E-CPU checkout. The capability flags are **declarations by the operator for the exact backend build**, not inferred by filename and not automatically certified by this tool:

~~~sh
python examples/llm_asm_ground_host.py --engine /path/to/llm.asm-vl/00-engine/bin/qwen35 --artifact-root /models/admitted-qwen35 --model-component model.gguf --source-evidence-json /models/model.source-evidence.json --supports-architecture YOUR_VERIFIED_ARCH --supports-tensor-type YOUR_VERIFIED_GGML_TYPE --prompt 'Explain the state transition.' --max-new-tokens 64
~~~

The declared architecture and tensor codecs must match the actual backend's supported range. An admission report only checks that the declaration covers the observed representation; it does not prove that the binary implements the required kernels or numerics. The example prints the output, E-CPU receipt, representation descriptor and local elapsed-time observation. It unloads the resident process in a finally block.

## 4. Backend profile and evidence

A profile binds:
- implementation_digest: SHA-256 of the exact engine executable;
- configuration.adapter_digest: SHA-256 of the E-CPU adapter source;
- configuration.gguf_representation_digest: the descriptor digest of this exact model file's parsed representation;
- configuration.supported_architectures: explicit architecture names the backend operator declares it supports;
- configuration.supported_tensor_types: explicit GGML codec names the backend operator declares it supports;
- Engine ABI version, model component path, GPU index, timeout, and maximum generated tokens;
- declared substrate/device and maximum JSON input/output byte lengths;
- explicit deterministic and effect-mode declarations.

Before launch, the adapter:
1. verifies the model bytes against the E-CPU artifact manifest and checks optional Structural-Vision SourceRef v1;
2. parses the bounded GGUF v2/v3 header, metadata and tensor directory;
3. checks tensor block geometry, aligned offsets, known byte extents, aliases, overlaps and file bounds;
4. evaluates the observed architecture and codec set against the profile declarations;
5. requires the profile to bind the exact representation digest and those capability declarations.

The parser and codec registry are specified in [GGUF-001 — GGUF representation Ground](GGUF_REPRESENTATION_GGF001.md). It is deliberately metadata-only: it does not dequantize weight blocks, decode tokenizer arrays into token semantics, prove architecture metadata relationships, or execute neural operators. Unknown/retired types remain opaque and are refused for execution.

The supported architecture/type lists are **backend declarations**, not automatically proven capabilities. The profile fingerprint makes the declaration auditable; it does not prove that the executable implements every listed kernel correctly. Qualification still requires independent numerical and real-device tests for the precise model, type, precision, architecture, executable and GPU.

The deterministic flag is a claim to be qualified by a real model/device test, not inferred merely because temperature is zero. It must remain false until repeated executions under the declared profile produce the same observation and the numerical path has been characterized. A nondeterministic profile can be called through LocalComputationalHost; it is not admitted by the current replay-safe Virtual Layer operator factory. Do not mark sampling as replay-safe by setting a flag.

The adapter is intentionally conservative:
- Linux x86-64 only;
- one complete GGUF model component, not an ASMBIN adapter or split-shard resolver;
- one resident engine process is bound to one E-CPU workload_id;
- one serialized generation operation at a time;
- maximum prompt, token, output, and wall-time bounds;
- protocol mismatch, malformed frame, timeout, or broken pipe terminates the child and requires explicit unload/reload;
- no shell is invoked; prompt contents are passed as framed data, not command-line arguments;
- the child is not an OS sandbox and runs with the receiver process's user permissions.

The ComputationalHostReceipt status remains **EXECUTED**. It binds artifact identity, backend fingerprint, request/workload identity, logical time, input digest, output digest, and output byte count. It is not a signature, authenticity statement, model-correctness certificate, or durable commit. Direct LocalComputationalHost use does not automatically traverse the Hypervisor. For receiver-authorized Virtual Layer execution, the existing TransitComputationalHost path must authorize the event; its current operator factory requires a deterministic pure backend profile, so an unqualified or sampled profile cannot yet be used on that path.

## 5. What this does not yet do

Engine ABI v1 is a process protocol, not a durable inference-session protocol. This adapter does **not** export or restore:
- K/V or Qwen3.5 DeltaNet recurrent state;
- sampler/RNG state or stop-sequence state;
- a portable continuation checkpoint;
- a cross-host state migration proof;
- an independent numerical verification of each generated token.

The NASM process owns its internal memory/cache while it is alive. Dense-engine prefix reuse is an optimization within that process; Qwen3.5 currently clears recurrent/KV state on a new BEGIN. Neither behavior is a portable E-CPU checkpoint.

A future stateful host extension should reuse E-CPU's existing ComputationalSessionStore, ComputationalObjectStore, state lineage, and recovery authorities. It must add a model-state schema and an explicit engine export/import or replay contract. Until then, unload/restart means a new realizer session, not a recoverable continuation.

## 6. Multi-file preflight boundary

The GMS-001 preflight is available for dense-Qwen3 only:

~~~python
from mailcpu.gguf_model_set_admission import (
    ModelShardComponent,
    admit_dense_qwen3_model_set,
)

preflight = admit_dense_qwen3_model_set(
    manifest=manifest,
    artifact_root=artifact_root,
    profile=profile,
    shard_components=(
        ModelShardComponent("weights/part-00001.gguf", 0),
        ModelShardComponent("weights/part-00002.gguf", 1),
    ),
    hf_ground=hf_ground,
)
assert preflight.execution_admitted is False
~~~

The component path/index pairs are explicit and independent of filenames or
argument order. The function verifies each file against the artifact manifest,
checks GGUF split metadata, composes the complete shard Ground, binds the
Qwen3/HFG geometry and role identities to the backend profile, and returns
source-addressed evidence. The profile must contain the matching
`artifact_manifest_digest`, `model_shard_components`,
`gguf_shard_set_digest`,
`qwen3_gguf_shard_set_crosswalk_identity`, and
`qwen3_shard_set_tensor_role_identity` values, as well as the declared
architecture and tensor codec lists.

This is not a substitute for LLM-HOST-001. The preflight deliberately does not
launch a process, and it does not compare tokenizer array payload bytes,
verify model weights, or qualify numerical execution. Do not call the current
single-file adapter with just one member of an admitted multi-file set.

## 7. Next research obligations

1. **Representation admission:** connect the SourceRef and composite manifest to a versioned GGUF/ASMBIN lens, tokenizer identity, tensor inventory, quantization codecs, and architecture-specific Model Ground.
2. **Numerical qualification:** compare CPU/GPU operator outputs against independent oracles and bind the covered model revision, device, precision, and tolerance into evidence.
3. **Observer intention:** extend the typed request beyond generate(prompt) to bind the task projection, stop policy, context horizon, and resource vector.
4. **Recoverable inference state:** extend the Engine ABI with versioned export/import or deterministic replay, then bind state and lineage to E-CPU's existing session recovery machinery.
5. **Host/path substitution:** run the same admitted intention through a second realizer and independently compare the requested observation. A different executable or process is not automatically a semantically equivalent realizer.

The first adapter is deliberately narrow: it proves the hosting seam can be composed without moving E-CPU authority into the model executable. GGUF-001 now supplies the metadata-only representation Ground used for pre-launch admission. The next step is to derive a semantic Model Ground and packed Weight Ground without hiding the remaining gaps.
