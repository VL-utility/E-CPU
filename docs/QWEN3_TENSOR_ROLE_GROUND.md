# QWEN3-ROLE-001 — dense Qwen3 tensor-role shape Ground

**Status: implemented, role-name and shape correspondence.** This is a dense-Qwen3 companion to GGUF-001, the shared Qwen3 GGUF/HFG geometry crosswalk, and MWS-003. It maps the roles expected by the pinned dense-Qwen3 GGUF loader to the tensor names and GGML-order dimensions observed in a GGUF Representation Ground.

It does not prove that an observed tensor contains the referenced HF checkpoint values, decode its packed representation, or establish numerical/functional equivalence.

## 1. Shared configuration Ground

Qwen3TensorRoleGround.build(gguf, hf) first requires a source-bound HFG descriptor and calls the shared qwen3_gguf_hf_crosswalk. That common relation checks:

- GGUF architecture and HFG model_type are both qwen3;
- layer count, context length, hidden width, feed-forward width, attention head counts and per-head dimensions;
- RMS normalization epsilon and RoPE frequency base under a FLOAT32-aware tolerance;
- tokenizer token-array count against vocab_size.

The common crosswalk identity binds the exact GGUF representation descriptor and HFG descriptor, source repository/revision, observation scope and pinned llama.cpp mapping. A configuration-only HFG description remains configuration evidence; it is not a header-observed tensor inventory or raw config-file authenticity proof.

## 2. Pinned dense-Qwen3 loader role profile

The role map is pinned to ggml-org/llama.cpp revision ee4671584cbb7da8a281e7ee846c61083fb63f58:

- convert_hf_to_gguf.py content blob 11fa4a353cd8eedd92156f487ed409c06b5810e6;
- gguf-py/gguf/constants.py content blob d2b4c86b28152347ab4695e16d15a48a8c97e562;
- native src/models/qwen3.cpp content blob 5059166e8220a7f9280fbbeaa51b0527aae83f1e.

For each dense layer, the native loader requests:
- attn_norm.weight;
- Q/K/V projections (the loader's QKV tensor helper resolves the individual or supported combined representation);
- attn_output.weight;
- attn_q_norm.weight and attn_k_norm.weight;
- ffn_norm.weight;
- ffn_gate.weight, ffn_up.weight, and ffn_down.weight.

Global tensors are token_embd.weight, output_norm.weight, and optional output.weight. If the GGUF output tensor is absent, the native Qwen3 loader duplicates the token embedding as its output tensor. The Ground records this as a loader fallback and keeps semantic tying policy unobservable; it does not assert two independently stored parameter arrays are bit-equal.

The role profile uses HFG dimensions:

- H = hidden_size;
- Q = num_attention_heads × head_dim;
- K = num_key_value_heads × head_dim;
- F = intermediate_size;
- V = vocab_size.

The exact dimensions in each role record use GGML order, where ne[0] is the innermost contiguous dimension. The implementation does not transpose or materialize payload values.

## 3. Structural result grades

Each TensorRoleObservation is one of:
- verified: the expected canonical GGUF tensor name exists and its observed dimensions match the pinned HF role shape in GGML order;
- contradiction: the required tensor exists but its dimensions differ, or a required role is absent;
- unobservable: the role is optional/conditional and its required evidence is not present (notably the tied output fallback).

The overall result is:
- ROLE_SHAPES_MATCHED when every required role is observed and shape-matched, with no contradiction;
- PARTIAL when some required roles are not observable;
- CONTRADICTED when an observed required role is inconsistent.

A complete role-shape result is not semantic admission. It means the observed tensor directory covers the pinned dense-Qwen3 loader's expected names/shapes.

## 4. Optional packed snapshot binding

The builder may receive an existing MWS-003 PackedGGUFWeightSnapshot. It must reference the exact same GGUF representation digest and source content digest. When present, role records include the content digest for the corresponding packed tensor object.

This binds raw packed tensor bytes to the role address. It does not decode qtypes, compare the packed bytes with HF checkpoint tensors, or establish numerical equivalence.

## 5. Explicit limits

The Ground does not prove:
- HFR header observation or HF tensor payload provenance;
- semantic equality between each HF operator and the corresponding GGUF tensor;
- QKV fusion/layout equivalence beyond the pinned name/shape profile;
- RoPE, Q/K normalization, attention, MLP, tokenizer or generation behavior;
- dequantization, kernel correctness, real-device support, or inference output;
- K/V state export/import or recovery.

Its claims are deliberately bounded:

~~~text
tensor_names_and_shapes_mapped = required roles observed and shape-matched
operator_semantics_verified = false
parameter_values_verified = false
packed_values_dequantized = false
numerical_equivalence_verified = false
tokenizer_semantics_verified = false
neural_execution_performed = false
~~~

## 6. Relationship to Qwen3-MoE

Dense Qwen3 and Qwen3-MoE share core attention/normalization patterns but do not share one feed-forward topology. The Qwen3-MoE path is defined separately in [GGUF-HFG-002 MoE tensor-role correspondence](GGUF_HF_QWEN3MOE_TENSOR_ROLES_001.md): it requires HFR header-observed tensor inventory and maps router/expert tensors, including the source-strided gate/up split. Do not treat the dense MLP gate/up/down roles as aliases for MoE expert roles.

The two family-specific role maps share GGUF-001 representation identity and the packed MWS-003 byte address space; their role schemas remain distinct.

## 7. Next frontier

The next common layer is codec-specific dequantization Ground: pin each qtype's scale/code bit fields, create canonical block vectors, and compare decoded values with independent upstream reference implementations. Only after that should the dense and MoE operator roles be tested numerically. The first executable host should remain one realizer among several, while E-CPU retains artifact, HFG, packed-weight, admission and receipt authority.
