# GGUF-001 — GGUF representation Ground

**Status: implemented, metadata-only representation contract.** This is the first structural admission layer for local GGUF model artifacts hosted by E-CPU. It is deliberately distinct from a semantic Model Ground and from a Model Weight Snapshot.

## 1. What this Ground establishes

The mailcpu.gguf_model_ground.GGUFRepresentationGround type describes one exact GGUF file object. It binds:

- the content digest and byte length already verified by the E-CPU composite artifact manifest;
- GGUF structural version (v2 or v3), byte order and global tensor alignment;
- selected model metadata such as general.architecture and split coordinates;
- a byte-coordinate inventory of every metadata key/value and tensor directory entry;
- raw GGML tensor dimensions in their native order (ne[0] is the contiguous dimension);
- the packed codec's block element count, block byte size, exact encoded extent and absolute file offset when the codec is known;
- the exact upstream GGUF specification and GGML type/layout source blobs used for the codec registry.

The descriptor has a deterministic, schema-domain-separated digest. The digest changes when source identity, metadata/tensor coordinates, codec interpretation, or registry revision changes.

The source file is not read in full by the representation parser. It trusts the exact content digest supplied from the artifact manifest, verifies the expected byte length and file-stat signature, and inspects only the bounded header/directory region. This avoids a second pass over a multi-gigabyte weight file.

## 2. Byte-size law

GGML tensor dimensions are recorded in native order. For a tensor with dimensions ne[0], ne[1], ..., ne[n-1] and codec block description (B elements, S bytes):

~~~text
row_bytes = (ne[0] / B) * S
row_count = product(ne[1:])
encoded_bytes = row_bytes * row_count
~~~

The first dimension must be divisible by the codec block size. Every addition/multiplication used for tensor address and extent calculation is checked against the GGUF u64 address range. The tensor's relative offset must be aligned to the file's declared alignment, and the resulting known extent must lie inside the data blob.

Exact, identical tensor spans can be represented as aliases. Partial overlaps are refused. A type code whose layout is unknown or retired remains in the directory with encoded_bytes = null; the parser does not invent a size or declare the complete layout verified.

The registry is pinned to:
- GGUF format specification: ggml-org/ggml at bb877c0c51f38c52ee2d5e41d58e3d0c20f3fed4, docs/gguf.md;
- type names: include/ggml.h content blob 0007fa18f80ed2f5d4bfee0cb36383d0c84201cf;
- block dimensions and byte sizes: src/ggml.c content blob 126167098cfacdde48e82b5c1955b69a68d8ee2a.

The GGML header calls its type enum authoritative and new values may be appended. This implementation therefore records a source revision and must be consciously updated when the pinned registry changes.

## 3. Bounded parser policy

| Boundary | Current limit |
| --- | ---: |
| GGUF structural versions | v2 and v3 |
| Header/directory bytes inspected | 64 MiB |
| Metadata entries | 100,000 |
| Tensor entries | 262,144 |
| Metadata key bytes | 65,535 |
| Tensor name bytes | 64 |
| Tensor dimensions | rank 1–4 |
| Total metadata array work | 2,000,000 elements |
| Nested array depth | 16 |
| Global alignment | power of two, at most 1 MiB |

The parser supports little-endian v2/v3 and big-endian v3. Unknown metadata keys are preserved by exact key/type/offset/length inventory. Selected string metadata is UTF-8 validated. Tokenizer arrays are structurally indexed by element type/count/byte range but their members are not decoded or semantically validated; token strings may contain non-UTF8 bytes.

A GGUF file with split.count greater than 1 is described as one shard. It is not considered a complete model by itself. The implemented [GGR-001 shard-set Ground](GGUF_SHARD_SET_GGR001.md) composes parsed per-file Grounds and verifies complete, unique index coverage, shared format and metadata invariants, source identities, and the model-wide tensor-name namespace. It returns a canonical aggregate descriptor and exact shard-relative tensor addresses.

GGR-001 is not yet wired into LLM-HOST-001: the resident adapter still accepts one model_component and binds one GGUF-001 descriptor. A multi-file model therefore remains refused by the current resident host. The next host integration must explicitly bind every artifact component and pass a supported multi-file representation to the engine; it must not silently select shard zero or treat the aggregate receipt as proof of numerical model support.

## 4. E-CPU host admission

The resident llm.asm adapter now requires the backend profile to bind three exact configuration fields:

- gguf_representation_digest: the digest of the parsed Ground for this exact model component;
- supported_architectures: explicit architecture labels the backend claims to accept;
- supported_tensor_types: explicit GGML tensor type names the backend claims to accept.

Before process launch the adapter verifies the component against the artifact manifest, checks optional Structural-Vision SourceRef v1 evidence, parses the GGUF representation, checks the file identity remained stable, and evaluates the declared architecture/codec list. Missing, unknown, retired, unaligned, out-of-file, overlapping or undeclared tensor layouts are refused.

These profile fields are **backend declarations**, not automatically proven capabilities. The profile digest makes the declaration auditable; it does not prove that the executable implements each kernel correctly. Qualification requires independent numerical and real-device tests for the precise model, type, precision, architecture, executable and GPU.

## 5. What this Ground does not establish

The descriptor intentionally reports:

- semantic_model_ground_admitted = false;
- weights_fully_verified = false;
- neural_execution_performed = false.

It does not prove the meaning of general.architecture, validate model-family metadata relationships, parse the model's tokenizer vocabulary into executable behavior, dequantize weights, prove numerical correctness, admit the recurrent/KV state transition, or establish a task-relative observer contract.

This must remain separate from E-CPU's existing architecture and weight work:

- **HF Model Ground (HFG-001):** describes architecture from its own source-pinned HF configuration/NSD observations. It is not automatically equivalent to a GGUF architecture string.
- **Model Weight Ground (MWS-001):** binds actual supported scalar tensor parameter bytes into a bit-exact weight snapshot. Do not cast Q4/Q6/etc. packed blocks into F32 arrays.
- **Packed GGML weight snapshot (MWS-003):** now binds exact GGUF tensor byte spans to E-CPU object manifests and provides raw block-coordinate navigation. It intentionally does not decode packed codes; see [MWS-003](PACKED_GGML_WEIGHT_GROUND_MWS003.md).
- **Computational host (M2):** selects and runs a declared realizer. The resident llm.asm adapter is one backend; successful process startup is not model understanding or task correctness.

## 6. First HFG configuration correspondence

The GGUF reader now retains the selected Qwen3-MoE scalar metadata used by the source-pinned crosswalk, including integer shape/architecture fields, FLOAT32/FLOAT64 norm and RoPE values, optional activation text, optional expert-normalization BOOL, and the tokenizer token-array count. This is a bounded selected-metadata projection; unselected keys remain in the raw inventory only.


The first family-specific bridge is implemented in [GGUF-HFG-001](GGUF_HF_QWEN3MOE_CROSSWALK_001.md). It pins the Qwen3-MoE conversion mapping to a specific llama.cpp revision and checks observed GGUF values for architecture, layer count, context, embedding width, dense/expert feed-forward widths, expert counts, attention geometry, RMS epsilon, RoPE base, and tokenizer array count against E-CPU's HFG descriptor.

This remains a configuration crosswalk. It does not turn the GGUF architecture string into a semantic Model Ground, authenticate a transcribed HF config file, map tensor names to operator roles, or prove model numerics. The next missing bridge is tensor-role correspondence over the GGUF directory and MWS-003 packed parameter space.

## 7. Dense and MoE Qwen3 role maps

The same metadata reader and GGUF byte-address Ground now support two independent family-specific tensor-role layers:
- [QWEN3-ROLE-001](QWEN3_TENSOR_ROLE_GROUND.md) for dense Qwen3 attention and MLP tensors;
- [GGUF-HFG-002](GGUF_HF_QWEN3MOE_TENSOR_ROLES_001.md) for Qwen3-MoE router/expert topology and aggregated gate/up slicing.

They share source identity, representation identity and MWS-003 packed byte storage. They do not share one interchangeable semantic operator profile.

## 8. Next refinement steps

1. Define an explicit crosswalk from a GGUF family and selected metadata into an E-CPU semantic Model Ground. Treat it as a partial, evidence-bearing translation, not an architecture-name alias.
2. Develop independently tested dequantization/reference oracles for the packed qtypes admitted by MWS-003, with explicit numerical tolerances and source-pinned codec revisions.
3. Prove the relationship between raw GGUF tensor coordinates and the semantic Model Ground's operator roles, including tied/aliased tensors and split-shard placement.
4. Qualify each backend's architecture, tensor codecs, state geometry and numerical tolerances against independent references.
5. Only after state schemas exist, add engine export/import or deterministic replay to E-CPU's computational session lineage.

The intended chain remains:

~~~text
verified bytes -> representation Ground -> semantic Model Ground
               -> weight snapshot -> capability admission
               -> observer intention -> realizer -> receipt/replay
~~~

The new implementation covers the first structural arrow and feeds pre-launch capability checks. It does not claim the later arrows are already proved.
