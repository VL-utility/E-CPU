# GGUF Shard-Set Ground (GGR-001)

## Purpose

GGR-001 composes individually parsed GGUF representation Grounds into one
source-bound description of a complete split model. It closes the gap between
per-file directory parsing and a backend being allowed to treat a shard set as
one model representation.

The implementation is in mailcpu/gguf_shard_set.py. It consumes
GGUFRepresentationGround values from GGUF-001; it does not re-read files,
replace the artifact manifest, or create a second parser.

## Admission conditions

A shard set is constructible only when:

1. Every input is a typed GGUF-001 representation Ground.
2. Every shard explicitly declares both split.no and split.count; parser defaults are not accepted as shard-set declarations.
3. Every shard declares the same split.count. The supplied number of shards equals that count, and every index
   0 .. split.count - 1 occurs exactly once.
4. The shard sources have distinct content digests.
5. GGUF version, byte order, alignment, architecture, and pinned codec
   registry provenance agree.
6. Every selected scalar metadata key shared by all shards has the same
   canonical value, except split.no, which is expected to vary per file.
7. Selected ARRAY metadata is compared by element type and item count only.
   File-relative offsets and encoded header lengths are retained in each
   shard's own representation digest; array payload bytes are not compared.
8. Tensor names are unique across the complete model-wide namespace.

Inputs may arrive in any order. The composed identity sorts by declared shard
index and binds each per-file representation digest, source digest, byte size,
and tensor inventory.

## Resulting identity and navigation

GGUFShardSetGround.descriptor_digest is a domain-separated SHA-256 digest of
the canonical aggregate descriptor under schema
mailcpu.gguf-shard-set-ground.v1.

tensor_address(name) resolves a model-wide tensor name to exactly one shard,
retaining the source content digest, per-shard representation digest, shard
index, and the tensor's file-relative byte span.

admission_report(...) checks the composed representation against explicitly
declared backend architecture and tensor-codec support. Its positive result
means only that the complete shard directory is structurally compatible with
those declarations.

## Explicit non-claims

GGR-001 does not:

- authenticate the origin of any shard;
- prove that a manifest's shard list is the intended upstream model;
- decode packed tensor values or prove tensor payload correctness;
- establish tokenizer semantics or split-shard tokenizer equivalence;
- prove architecture/operator semantics or admit a semantic Model Ground;
- qualify CPU, GPU, bare-metal, or E-CPU numerical execution;
- verify KV/DeltaNet state portability or session recovery.

The report therefore always leaves semantic_model_ground_admitted and
weights_fully_verified false and numeric_qualification as not-performed.
Unknown and retired codecs remain opaque and prevent representation admission
to a backend that requires a complete tensor layout.

## Verification

The tests cover index completeness and uniqueness, order-independent
identity, source binding, global tensor-name uniqueness, shared architecture
and metadata compatibility, format agreement, safe rejection of unknown
codecs, and explicit non-claims.

## Shared metadata and array scope

GGR-001 exposes `shared_selected_metadata` for downstream configuration
crosswalks. Scalar values are identical across shards. ARRAY summaries preserve
only the observed element type and count and always state
`payload_verified = false` and `payload_bytes_compared = false`. The aggregate
still binds the exact per-shard metadata coordinates through each underlying
GGUF-001 representation descriptor.

This allows physical header placement to vary without confusing file-relative
coordinates with model-level equality. It does not assert that two arrays with
the same type and count contain the same values.
