# GGUF-HFG-001 — Qwen3-MoE configuration crosswalk

**Status: implemented, configuration-correspondence only.** This is the first evidence-bearing bridge from a concrete GGUF representation Ground (GGUF-001) to E-CPU's existing HF Model Ground (HFG-001). It is not yet a full semantic Model Ground, tensor-role map, tokenizer Ground, or numerical execution contract.

## 1. Why a crosswalk rather than an architecture-name alias?

The GGUF architecture label for the Qwen3 mixture-of-experts family is qwen3moe; the HFG family is qwen3_moe; the Hugging Face architecture class is Qwen3MoeForCausalLM.

Those three names are related by an upstream conversion implementation, not by spelling. The crosswalk pins the mapping to ggml-org/llama.cpp revision ee4671584cbb7da8a281e7ee846c61083fb63f58 and checks actual metadata values from the GGUF file against an independently constructed HFG descriptor.

The pinned conversion sources are:

- [common TextModel.set_gguf_parameters](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/conversion/base.py): writes block count, context, embedding width, feed-forward width, attention head counts, RoPE frequency base, RMS epsilon, expert counts and head dimensions from the source configuration.
- [Qwen conversion classes](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/conversion/qwen.py): registers Qwen3MoeForCausalLM as QWEN3MOE; the Qwen3-MoE class inherits the Qwen2-MoE conversion's additional expert feed-forward length and tensor transformation logic.
- [GGUF metadata-key constants](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/gguf-py/gguf/constants.py) and [runtime key/architecture strings](https://github.com/ggml-org/llama.cpp/blob/ee4671584cbb7da8a281e7ee846c61083fb63f58/src/llama-arch.cpp): establish the exact names of the persisted keys.

The descriptor records the source revision and the content blob identities for the four conversion/key files. A later upstream change requires a new crosswalk revision and new fixtures.

## 2. Required value correspondences

The crosswalk refuses if a required field is absent, uses the wrong scalar type, or disagrees with the HFG configuration.

| GGUF metadata | HFG configuration | Check |
| --- | --- | --- |
| general.architecture = qwen3moe | model_type = qwen3_moe, architecture includes Qwen3MoeForCausalLM | Exact family pair |
| qwen3moe.block_count | num_hidden_layers | Exact integer |
| qwen3moe.context_length | max_position_embeddings | Exact integer |
| qwen3moe.embedding_length | hidden_size | Exact integer |
| qwen3moe.feed_forward_length | intermediate_size | Exact integer |
| qwen3moe.expert_feed_forward_length | moe_intermediate_size | Exact integer |
| qwen3moe.expert_count | num_experts | Exact integer |
| qwen3moe.expert_used_count | num_experts_per_tok | Exact integer |
| qwen3moe.attention.head_count | num_attention_heads | Exact integer |
| qwen3moe.attention.head_count_kv | num_key_value_heads | Exact integer |
| qwen3moe.attention.key_length / value_length | head_dim | Exact integer |
| qwen3moe.attention.layer_norm_rms_epsilon | rms_norm_eps | Bounded float |
| qwen3moe.rope.freq_base | rope_theta | Bounded float |
| tokenizer.ggml.tokens array count | vocab_size | Exact array count |

The float comparison allows a relative tolerance of 1e-7 and an absolute floor of 1e-12 to account for GGUF FLOAT32 storage. The observed and expected values, absolute difference, and tolerance are all included in each correspondence record. This is a field-level representational comparison, not an operator-level numerical acceptance test. If qwen3moe.hidden_activation is present, it is compared exactly with hidden_act; if absent, that activation evidence remains unresolved.

### Optional router-normalization field

If qwen3moe.expert_weights_norm exists in a particular GGUF, it is compared exactly with HFG norm_topk_prob. The pinned Qwen3-MoE converter class does not itself emit this field in its set_gguf_parameters override; therefore, absence remains explicitly unresolved. The crosswalk does not silently assume the HFG setting was serialized or that a particular runtime default reproduces it.

## 3. Evidence grades remain separate

A result binds:

- the exact GGUF Representation Ground descriptor and source digest;
- the exact HFG descriptor digest, repository, commit revision, and observation scope;
- the pinned llama.cpp conversion/key-source revision;
- every matched key, expected value, observed value and comparison law.

The HFG descriptor can carry config_only or hfr_header_observed scope. The current pinned configuration profiles in examples/hf_pinned_model_configs.json are transcribed configuration facts, not raw config-file SHA-256 attestations. The crosswalk preserves that grade and records raw_configuration_file_authenticated = false.

If all GGUF tensor codecs are known and the file is a single-file model, the result also exposes the MWS-003 packed parameter-space digest. This only establishes that the packed coordinate space can be formed from GGUF-001. It does not ingest or verify the model's weight payload objects; that is a separate PackedGGUFWeightSnapshot.ingest() operation.

## 4. What the crosswalk does not establish

The following remain unresolved:

- tokenizer token bytes are counted but not decoded into executable vocabulary or tokenization behavior;
- no chat template, added-token policy, merges, BOS/EOS handling, or generation configuration is compared;
- tensor names/shapes are not translated into Q/K/V, normalization, attention output, router, expert gate/up/down, embedding or output-head roles;
- HFG Q/K normalization and exact operator order are not proven by configuration equality;
- MoE routing, top-k selection and expert-weight normalization are not numerically qualified;
- GGML packed blocks remain raw code-and-scale bits; no dequantization is performed;
- KV/cache/session-state layout and transition behavior are not admitted;
- no neural operator is invoked and no output is compared with an independent oracle.

The result therefore reports:

~~~text
configuration_correspondence = matched
semantic_model_ground_admitted = false
tensor_roles_admitted = false
tokenizer_semantics_admitted = false
weights_fully_verified = false
numerical_qualification = not-performed
neural_execution_performed = false
~~~

## 5. Example

Given an already parsed GGUF Representation Ground and an HFG descriptor:

~~~python
from mailcpu import Qwen3MoEGGUFHFCrosswalk

crosswalk = Qwen3MoEGGUFHFCrosswalk.from_grounds(gguf_ground, hfg_ground)
descriptor = crosswalk.to_dict()

print(crosswalk.identity)
print(descriptor["correspondences"])
print(descriptor["evidence_status"])
~~~

Any required missing field or mismatch raises GGUFSemanticCrosswalkRefused; it is not turned into a warning or a best-effort match.

## 6. Tensor-role frontiers

The Qwen3-MoE tensor-role crosswalk is implemented in [GGUF-HFG-002](GGUF_HF_QWEN3MOE_TENSOR_ROLES_001.md). It binds source-observed HFR tensor names/shapes to the pinned Qwen3-MoE GGUF tensor names, shapes, and expert gate/up split law.

Dense Qwen3 is mapped by a separate [QWEN3-ROLE-001](QWEN3_TENSOR_ROLE_GROUND.md) Ground. The two role maps share the GGUF representation and packed-weight layers but retain distinct feed-forward and state semantics.

The next common step is to bind each family-specific role record to MWS-003 packed tensor snapshot objects, then construct codec-specific dequantization Grounds with independent byte vectors and numerical reference checks.

The architecture-level chain is now explicit:

~~~text
verified file bytes
  -> GGUF representation Ground
  -> Qwen3-MoE configuration crosswalk to HFG
  -> packed MWS-003 parameter space / exact weight snapshot
  -> tensor-role Ground
  -> codec and operator qualification
  -> observer intention and realized transition
~~~

This milestone closes only the configuration-correspondence arrow. It does not claim that the later arrows have been implemented.
