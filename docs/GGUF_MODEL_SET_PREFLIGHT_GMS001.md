# GGUF Model-Set Preflight (GMS-001)

## Status and scope

GMS-001 preflight is implemented as
\`mailcpu.gguf_model_set_admission.admit_dense_qwen3_model_set\`.

This is a manifest-bound structural admission function. It does not start
LLM-HOST-001, construct an Engine ABI process, or claim split-model inference
is supported. The resident adapter and native llm.asm loader remain
single-file. A successful preflight is not an execution receipt.

## Explicit component binding

Callers supply a typed \`ModelShardComponent(path, split_index)\` for each
GGUF file. The association is independent of input order and file naming. It
must cover each index exactly once from zero through the number of files minus
one.

Every selected component must appear in the E-CPU
\`ComputationalArtifactManifest\`. The preflight independently re-hashes each
regular file beneath the non-symlink artifact root, checks the manifest size
and SHA-256, checks file stability during hashing, and asks GGUF-001 to parse
the exact digest/size/stat signature. The GGUF header's \`split.no\` must equal
the explicit component index; \`split.count\` must equal the selected set size.

A single \`source_evidence\` wrapper is rejected for a multi-file artifact
because its SourceRef binds one complete object, not all components. Optional
\`source_evidence_by_component\` metadata may provide one SourceRef per shard.
Those records are validated against their respective bytes and must be part
of the artifact manifest identity; an external unbound mapping is refused.

## Structural model chain

The preflight reconstructs:

1. one GGUF-001 \`GGUFRepresentationGround\` per component;
2. one GGR-001 \`GGUFShardSetGround\` for complete index coverage, shared
   format/metadata constraints and a unique model-wide tensor namespace;
3. one Q3SG-001 HFG configuration crosswalk;
4. one Q3SG-001 dense-Qwen3 tensor-role Ground, reusing the existing role
   catalogue and retaining each observed role's exact source-shard address.

The selected backend profile must declare GPU/pure operation, dense \`qwen3\`,
and its supported tensor codecs. It must bind the complete artifact manifest
digest, the ordered path/index/source-digest triples, the aggregate GGR digest,
the Q3SG crosswalk identity, the Q3SG role identity, and its supported
architecture/codec declarations.

A role Ground that is partial or contradicted is refused. This is still only
structural evidence: tokenizer array payload bytes are not compared by GGR or
Q3SG; weight payload equality, operator semantics, numerical output and
real-device behavior remain unqualified.

## Output and non-claims

The returned \`GGUFModelSetPreflight\` exposes per-shard source and
representation identities, aggregate GGR evidence, Q3SG geometry and role
evidence, and the backend representation admission report.

Its \`execution_admitted\` property is always false. Its evidence explicitly
leaves the following false:

- tokenizer payload byte comparison and tokenizer semantics;
- packed weight payload verification;
- operator semantics and neural execution;
- split-model execution admission.

The existing single-file LLM-HOST-001 is unchanged. Do not pass the preflight
result to it as permission to load shard zero or synthesize a concatenated
file.

## Verification

\`tests/test_gguf_model_set_admission.py\` supplies small synthetic split
GGUFs and covers out-of-order component declarations, manifest byte
verification, explicit index/header agreement, exact backend profile binding,
and rejection of a single-file SourceRef wrapper for a multi-file artifact.
