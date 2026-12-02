# MWS-003 — Packed GGML weight snapshots

**Status: implemented exact packed-byte snapshot and block navigation.** This contract extends E-CPU's addressable model-weight work without weakening MWS-001's scalar parameter-space rules.

## 1. Why a separate weight Ground exists

MWS-001 admits exact byte-aligned scalar parameter encodings such as F32, F16 and BF16. It deliberately refuses an unknown quantized dtype rather than pretending a packed quantization block is an array of floating-point scalars.

GGML Q4/Q5/Q6/Q8 and IQ formats are not ordinary scalar tensors. A block contains packed codes plus scale/minimum/auxiliary bit fields, and the number of logical values per block is not the number of bytes in that block. The semantics of those bits depend on an exact qtype and block codec.

MWS-003 therefore adds a **packed byte-coordinate space**, not a new floating-point dtype. It keeps the original scalar MWS intact.

## 2. Parameter-space geometry

The source of authority is an admitted GGUFRepresentationGround (GGUF-001). For each tensor, the packed space records:

- tensor name and GGML-order dimensions;
- numeric GGML type ID and the pinned registry name;
- logical elements per codec block and encoded bytes per block;
- blocks per row, encoded row bytes, row count and total encoded bytes;
- absolute GGUF-file byte offset and any exact-alias relationship.

For dimensions ne[0], ..., ne[n-1] and a pinned codec (B,S):

~~~text
blocks_per_row = ne[0] / B
row_bytes      = blocks_per_row * S
row_count      = product(ne[1:])
encoded_bytes  = row_bytes * row_count
~~~

The first dimension is the innermost contiguous GGML dimension. All extents are checked against the u64 address space. The tensor geometry is re-derived and checked again when a PackedGGUFTensorSpace is constructed; a caller cannot make an arbitrary type ID carry an invented block size.

A parameter space is bound to:
- the GGUF representation descriptor digest;
- the complete source-file SHA-256;
- GGUF structural version;
- pinned codec registry schema.

Its identity is domain-separated and changes when the representation or packed coordinate geometry changes.

## 3. Exact snapshot storage

PackedGGUFWeightSnapshot.ingest(ground, path, store) uses the existing E-CPU ComputationalObjectStore:

1. Rebuild the packed parameter space only from a typed admitted GGUF Ground.
2. Open the exact source as a regular read-only file, rejecting a final symlink and a mismatched byte length.
3. Hash the complete source and require equality with the Ground's source digest.
4. Check that the file's device/inode/size/mtime/ctime signature remains stable.
5. Stream each exact tensor byte span to store.put_stream; the returned objects must be typed E-CPU ComputationalObjectManifest instances with exact expected lengths.
6. Check the source stat signature again before publishing the immutable snapshot.

The snapshot identity binds the representation digest, packed parameter-space digest and each tensor object's content digest. It is independent of page size/backing allocation. The existing ComputationalObjectStore remains the sole page/object authority; MWS-003 does not introduce a second object store.

## 4. Block navigation is byte navigation

PackedGGUFWeightSnapshot.observe_block(store, tensor, row, block_in_row) resolves one bounded block from the corresponding content-addressed tensor object. It returns:

- snapshot, parameter-space, representation and source identities;
- qtype ID/name and tensor dimensions;
- row and block coordinates;
- logical element start/count;
- tensor-relative and GGUF-file-relative byte offsets;
- exact raw block bytes, hex representation and SHA-256.

The result explicitly states:

~~~text
value_semantics = raw-packed-code-and-scale-bits
dequantization_performed = false
~~~

It does **not** return an invented floating-point vector, infer quantization scales beyond what the pinned codec actually encodes, or claim that one tensor is a semantically identified neural operator.

Full tensor materialization requires an explicit caller-supplied byte ceiling. verify_all checks the individual E-CPU object manifests using the existing object store.

## 5. Refusal boundaries

The current implementation refuses:
- unknown or retired GGML type codes;
- split GGUF models until a complete shard-set Ground exists;
- incomplete or non-verified tensor layouts;
- forged block geometry inconsistent with the pinned GGML type registry;
- tensor offset/extent overflow;
- missing, duplicate or size-inconsistent object manifests;
- source files that differ from the represented digest/length or mutate during publication;
- block coordinates outside the tensor and full-tensor reads over the explicit materialization budget.

Exact tensor aliases may produce separate logical names pointing to byte-identical content-addressed objects. This is expected: alias identity is a representation relation, not a second copy of parameter data.

## 6. Relationship to existing E-CPU Grounds

| Contract | What it identifies | What it does not imply |
| --- | --- | --- |
| SourceRef v1 | Source bytes, revision label, scope and provenance metadata | Authenticity of the supplier |
| GGUF-001 | File format, metadata/tensor directory, pinned packed codec extents | Semantic architecture or tensor roles |
| HFG-001 | Architecture/state description from its own pinned configuration/NSD evidence | That a GGUF architecture string is equivalent to a given HF family |
| MWS-001 | Exact scalar parameter point in supported scalar tensor spaces | Packed Q4/Q6 semantics |
| **MWS-003** | Exact packed GGML tensor bytes and block coordinates | Dequantized values, operator semantics, inference correctness |
| M2 host adapter | Executes a declared realizer and returns an E-CPU receipt | Token correctness, durable session state or cross-host recovery |

Do not silently fold MWS-003 into MWS-001. A packed qtype becomes a scalar representation only after a separately versioned codec transformation, exact bit-level decoder, independent reference vectors and a stated numerical error contract have been implemented and qualified.

## 7. Tests

tests/test_packed_gguf_weight_ground.py covers:
- F32, Q8_0 and Q4_0 packed geometry;
- byte-for-byte ingestion into the real E-CPU object store;
- raw block navigation with exact block/file offsets and hashes;
- row/block bounds and materialization budgets;
- unknown/retired types and split-model refusal;
- source digest/size mismatch and mutation during object publication;
- deterministic snapshot identity;
- exact alias content sharing;
- forged representation and non-E-CPU manifest refusal.

The fixtures are synthetic. They qualify the storage/coordinate contract only; they do not prove a real model was interpreted, dequantized, or executed correctly.

## 8. Next research frontier

1. Define a pinned, independently tested dequantization contract for the supported GGML qtypes, with canonical code/scale vectors and bit-exact or tolerance-scoped reference decoders.
2. [GGUF-HFG-001](GGUF_HF_QWEN3MOE_CROSSWALK_001.md) now provides a source-pinned Qwen3-MoE configuration correspondence; it does not yet admit a semantic Model Ground.
3. [GGUF-HFG-002](GGUF_HF_QWEN3MOE_TENSOR_ROLES_001.md) now binds the Qwen3-MoE HFR/GGUF tensor names and shapes to pinned loader roles, including the aggregate expert gate/up split plan. It does not compare parameter payload values.
4. Connect every mapped role to MWS-003 exact packed tensor snapshot objects, then add codec-specific dequantization and independent reference checks.
5. Admit Qwen3/Qwen3-MoE operator numerics first, then Qwen3.5's hybrid attention/DeltaNet state and MoE topology as a separate Ground revision.
6. Only after operator/state contracts are established, qualify a real llm.asm executable/device against those parameter spaces and the declared observer intention.

The implemented milestone makes a quantized model's original parameter bytes addressable inside E-CPU without converting their meaning prematurely. That is a necessary substrate for description-native operation, not yet the operation itself.
