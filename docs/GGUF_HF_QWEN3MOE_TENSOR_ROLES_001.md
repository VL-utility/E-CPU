# GGUF-HFG-002 — Qwen3-MoE tensor-role correspondence

**Status: implemented, structural tensor-role Ground.** This is the next layer after GGUF-001 representation admission and GGUF-HFG-001 configuration correspondence. It maps HFR header-observed tensor names and shapes to canonical GGUF tensor names and the native Qwen3-MoE loader's expected shapes. It does not compare weight values or admit neural execution.

## 1. Admission inputs

The crosswalk requires three already formed descriptions:

1. **GGUF Representation Ground (GGUF-001):** one little-endian, single-file GGUF v2/v3 object with every tensor codec and byte extent known.
2. **HF Model Ground (HFG-001):** Qwen3-MoE configuration plus an HFR header-observed Safetensors inventory. A config-only description is not enough to bind tensor roles.
3. **GGUF-HFG-001 configuration crosswalk:** the exact qwen3moe / qwen3_moe configuration correspondence for these same two Ground identities.

The HFR inventory is rechecked for unique names, admitted scalar dtypes, positive shapes, byte-size/shape agreement, valid header digests, u64-bounded offsets, and non-overlapping source ranges. The crosswalk then binds each record to the exact HFR inventory entry and exact GGUF tensor entry.

This first role map deliberately refuses:
- big-endian GGUF or split-shard GGUF;
- a non-Qwen3-MoE HFG family;
- attention_bias=true;
- a layer that HFG describes as dense rather than MoE;
- incomplete or unknown GGUF codec layouts;
- an HFR inventory that does not contain the required checkpoint tensor;
- per-expert checkpoint tensor naming rather than the aggregated gate_up_proj representation;
- a fused GGUF ffn_gate_up_exps destination;
- shared-expert or other extra tensors that have not been mapped by this revision.

Unknown and additional tensor names are not discarded. They appear in unmapped_hf_tensor_names or unmapped_gguf_tensor_names and make the result partial.

## 2. Source-pinned conversion and native-loader contract

The crosswalk pins the mapping to ggml-org/llama.cpp revision ee4671584cbb7da8a281e7ee846c61083fb63f58 and the following exact source blobs:

| Source | Content blob |
| --- | --- |
| conversion/base.py | 025dc479085dd8c55a8a6c0647eb5fd2231122d3 |
| conversion/qwen.py | 02e4cb3edc4a040031ad4c339bcb83d8f003700d |
| gguf-py/gguf/tensor_mapping.py | 3fe84b7d1f338f6e092f698909c2f314316a3720 |
| gguf-py/gguf/constants.py | d2b4c86b28152347ab4695e16d15a48a8c97e562 |
| src/llama-arch.cpp | 7ce297e19a85b2b48c5004ccf92b582a3d8f376e |
| src/llama-arch.h | 9e7eb99aaea9e6da9f5cc5a4be9f299b3d2ae907 |
| src/models/qwen3moe.cpp | 53e230477a379a0eef3313c30dd1852c35b52075 |

The pinned converter defaults used by this mapping are fuse_qkv=false and fuse_gate_up_exps=false. The native Qwen3-MoE model loader requests separate Q, K, V and separate expert gate, up and down tensor types. A fused tensor name is therefore not an interchangeable alias under this revision.

The Qwen3-MoE converter inherits the Qwen2-MoE tensor conversion. Its aggregated expert path accepts model.layers.{i}.mlp.experts.gate_up_proj.weight, splits axis 1 into gate and up halves, and emits separate gate/up tensors. The down projection remains a separate source tensor. The exact per-expert source layout is intentionally not generalized by this first crosswalk.

## 3. Global tensor roles

| Role | HFR source name | HFR shape | GGUF target | GGUF shape (ne[0] first) |
| --- | --- | ---: | --- | ---: |
| Token embedding | model.embed_tokens.weight | [V,H] | token_embd.weight | [H,V] |
| Final normalization | model.norm.weight | [H] | output_norm.weight | [H] |
| Output head | lm_head.weight | [V,H] | output.weight | [H,V] |

For direct matrix mappings, the shape law reverses the PyTorch/HFR shape tuple into GGML dimension order while preserving the source's contiguous element order. Vectors retain their shape.

If tie_word_embeddings=true and both HFR lm_head.weight and GGUF output.weight are absent, the role record captures the pinned native loader's fallback: it duplicates the token embedding as the output tensor. This is recorded as a configuration/loader relation, not as independently verified byte equality between two parameters. If only one side is present, the crosswalk refuses the unresolved asymmetry.

## 4. Per-layer roles

Let:
- H = hidden_size;
- Q = num_attention_heads × head_dim;
- K = num_key_value_heads × head_dim;
- E = num_experts;
- F = moe_intermediate_size.

For every HFG layer, layer_kind(i) must be moe. The following table defines the pinned mapping:

| Role | HFR source suffix | HFR shape | GGUF target suffix | GGUF shape |
| --- | --- | ---: | --- | ---: |
| Attention normalization | input_layernorm.weight | [H] | attn_norm.weight | [H] |
| Query projection | self_attn.q_proj.weight | [Q,H] | attn_q.weight | [H,Q] |
| Key projection | self_attn.k_proj.weight | [K,H] | attn_k.weight | [H,K] |
| Value projection | self_attn.v_proj.weight | [K,H] | attn_v.weight | [H,K] |
| Query normalization | self_attn.q_norm.weight | [head_dim] | attn_q_norm.weight | [head_dim] |
| Key normalization | self_attn.k_norm.weight | [head_dim] | attn_k_norm.weight | [head_dim] |
| Attention output | self_attn.o_proj.weight | [H,Q] | attn_output.weight | [Q,H] |
| Feed-forward normalization | post_attention_layernorm.weight | [H] | ffn_norm.weight | [H] |
| Router | mlp.gate.weight | [E,H] | ffn_gate_inp.weight | [H,E] |
| Expert gate | mlp.experts.gate_up_proj.weight (gate slice) | source [E,2F,H] | ffn_gate_exps.weight | [H,F,E] |
| Expert up | mlp.experts.gate_up_proj.weight (up slice) | source [E,2F,H] | ffn_up_exps.weight | [H,F,E] |
| Expert down | mlp.experts.down_proj.weight | [E,H,F] | ffn_down_exps.weight | [F,H,E] |

The exact target tensor names are derived from the pinned GGUF TENSOR_NAMES registry and Qwen3-MoE native loader create_tensor calls. The crosswalk does not infer roles from arbitrary name suffixes.

## 5. Expert gate/up split: exact strided source spans

This split deserves its own law. The aggregated HFR source is a row-major tensor with shape:

~~~text
[E, 2F, H]
~~~

It is not valid to describe the gate half or up half as one globally contiguous byte range: each expert's gate and up slices alternate in the source tensor.

Let w be the byte width of one HFR scalar element. For expert index e and selected axis-1 start s (s=0 for gate, s=F for up), the byte offset within the HFR tensor is:

~~~text
offset(e, s) = (e * 2F + s) * H * w
length        = F * H * w
shard_offset  = HFR data_offset + offset(e, s)
~~~

For each destination tensor, the crosswalk records one exact segment per expert, in ascending expert ID. The segments are concatenated to form the [E,F,H] logical tensor, then interpreted in reversed GGML shape order [H,F,E]. It records the HFR shard, tensor-relative offset, shard-relative data offset, byte length, and logical slice coordinates for every segment.

A complete role record therefore binds the source slice plan and the GGUF target shape/address. It still does not compare the actual source bytes against target GGUF bytes; conversion quantization may change their representation.

## 6. Meaning of a complete result

tensor_roles_admitted=true means:
- every expected global and per-layer role for this narrow Qwen3-MoE loader profile has a source/target record;
- each source name and shape is present in the exact HFR inventory;
- each target name, shape, codec and file extent is present in the exact GGUF representation Ground;
- all expert source segments obey the pinned split law;
- every HFR tensor and every GGUF tensor is accounted for, with no unreported extras.

It does not mean that the two tensor payloads are equal or that the model's semantics have been proved. A partial result is still useful: every matched role remains addressable, and all unmapped tensors are retained for the next crosswalk revision.

## 7. Evidence that remains unresolved

The descriptor explicitly keeps these claims false:
- semantic_model_ground_admitted;
- hfr_parameter_payloads_verified;
- gguf_parameter_payloads_compared_to_hfr;
- dequantization_performed;
- tokenizer_semantics_admitted;
- neural_execution_performed.

It does not validate tokenizer bytes, chat templates, RoPE execution, Q/K normalization numerics, router scoring/top-k order, expert weighting, activation execution, KV/cache state, or any model output. HFR header evidence binds names/shapes/offsets, not parameter payload bytes. GGUF-001 binds tensor byte extents, not decoded scalar values. MWS-003 binds raw packed tensor objects, but this crosswalk does not ingest those objects or dequantize them.

The intended next step is to connect these role records to MWS-003 PackedGGUFWeightSnapshot identities and then construct per-codec dequantization Grounds with independent byte vectors/reference decoders. Only after that can operator-level numerical comparisons be claimed.

## 8. Dense-Qwen3 sibling Ground

The dense-Qwen3 counterpart is documented in [QWEN3-ROLE-001](QWEN3_TENSOR_ROLE_GROUND.md). Both role maps use the same GGUF-001 Representation Ground, but their model-family and feed-forward contracts are different. The dense MLP gate/up/down tensors must not be substituted for the MoE router and expert tensors.

## 9. Example

~~~python
from mailcpu import (
    GGUFRepresentationGround,
    HFModelGround,
    Qwen3MoEGGUFTensorRoleCrosswalk,
)

gguf = GGUFRepresentationGround.from_file(
    model_path,
    expected_content_digest=manifest_component.content_digest,
    expected_size_bytes=manifest_component.size_bytes,
)
hfg = HFModelGround.from_nsd(pinned_hfr_nsd)

roles = Qwen3MoEGGUFTensorRoleCrosswalk.from_grounds(gguf, hfg)
descriptor = roles.to_dict()

print(roles.identity)
print(descriptor["evidence_status"])
print(descriptor["unmapped_hf_tensor_names"])
print(descriptor["unmapped_gguf_tensor_names"])
~~~

A missing required tensor or any name/shape/extent mismatch raises GGUFTensorRoleCrosswalkRefused. The crosswalk never fills a missing tensor with a zero array or a guessed alias.

An optional MWS-003 PackedGGUFWeightSnapshot may be supplied. It must bind the same representation and source digests. Each mapped target then records its exact packed object content digest, and the role Ground identity binds the snapshot identity. This is byte-object identity only: it does not compare the GGUF object to the source HFR payload.
