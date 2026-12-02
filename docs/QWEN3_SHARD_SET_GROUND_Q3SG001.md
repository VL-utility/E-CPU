# Qwen3 GGUF Shard-Set Ground (Q3SG-001)

## Purpose

Q3SG-001 composes the existing HFG configuration Ground, GGUF-001 per-file
representation, GGR-001 complete shard set, and the already pinned dense-Qwen3
GGUF/HF geometry and tensor-role profiles.

It is deliberately split into two results:

- `qwen3_gguf_shard_set_hf_crosswalk` compares Qwen3 configuration metadata
  common to every shard with the HFG configuration.
- `Qwen3ShardSetTensorRoleGround.build` reuses the existing
  `_role_specs` catalogue from QWEN3-ROLE-001 and resolves each expected tensor
  name across the model-wide GGR-001 namespace.

No new Qwen3 tensor naming convention is introduced.

## Configuration correspondence

The shard-set crosswalk requires dense `qwen3`, little-endian GGUF v2/v3,
all required integer and float geometry keys common to every shard, and a
common tokenizer token ARRAY with STRING element type and the HFG vocabulary
count.

The aggregate binds the GGR-001 descriptor, every source digest and every
per-file representation digest. The common tokenizer ARRAY projection
intentionally compares only its element type and count. Per-file offsets and
array byte lengths belong to the individual representation digests and may
differ; token payload bytes are not decoded or compared.

A geometry match is not tokenization equivalence, raw HF config authentication,
or semantic model admission.

## Model-wide tensor roles

The tensor-role Ground maps the existing dense-Qwen3 roles across shards:
embeddings, output and layer norms, Q/K/V, attention output, and dense MLP
gate/up/down projections. For every observed role, its evidence includes
`source_address`, including source content digest, shard index, shard count,
per-shard representation digest, and exact tensor-directory entry.

A role with matching GGML-order dimensions is marked structurally verified.
A missing required role or shape mismatch remains a contradiction. Tied
output-head absence remains unobservable rather than being inferred as a
storage or semantic alias.

The cross-shard tie check is stricter than file-relative offset equality:
two tensors can be called a storage alias only when they resolve to the same
source file and the observed local storage coordinates match.

## Explicit non-claims

Q3SG-001 does not:

- decode tokenizer arrays, compare token bytes across shards, or prove
  tokenizer behavior;
- compare GGUF packed tensor payloads with HF tensor payloads;
- create a multi-shard MWS-003 packed snapshot;
- dequantize packed blocks or prove numerical weights;
- establish operator semantics, model behavior, or inference correctness;
- admit the current llm.asm single-file resident host to split-model execution;
- qualify GPU, CPU, bare-metal, KV-cache, or recurrent-state behavior.

The existing MWS-003 and resident LLM-HOST-001 contracts remain single-file
until separately generalized. Engine ABI v1 is unchanged.
