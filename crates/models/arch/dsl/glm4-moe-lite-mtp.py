# The GLM-4.7-Flash multi-token-prediction head, in torch-idiom Python. Parsed by scratchy
# (compiler/frontend/src/parse_python.rs), never executed by the compiler.
#
# DeepSeek-V3-style MTP (`num_nextn_predict_layers: 1`): drafts the token after next. Row t
# reads the target model's final (post-norm) hidden state `target_hidden[t]` and the embedding
# of the token that follows it, RMSNorms each, fuses them with `eh_proj`, and runs one decoder
# layer of the target's own kind — absorbed multi-head latent attention over its OWN latent KV
# cache (the target's positions) and the target's sigmoid-routed MoE with its plain-add shared
# expert (the head's layer sits past the target's `first_k_dense_replace`, so it is never the
# dense MLP). `shared_head.norm` is its final norm. `embed_tokens` / `lm_head` are the target's,
# lent by the loader (the checkpoint's own copies, `embed_tokens` and `shared_head.head`, are
# the target's tensors). The final `normed` is what the next draft depth reads as its own
# `target_hidden`.
import torch
import torch.nn.functional as F


@forward(workloads=[1, 2, 4, 8, 64, 256, 512, 1024, 2048, 4096])
def glm4_moe_lite_mtp():
    embeds = rmsnorm(embed(input_ids, embed_tokens), enorm)
    hidden = rmsnorm(target_hidden, hnorm)
    hidden_states = gemm(concat(embeds, hidden), eh_proj)
    for layer in range(num_hidden_layers):
        normed = rmsnorm(hidden_states, input_layernorm[layer])
        q_a = rmsnorm(gemm(normed, self_attn.q_a_proj[layer]), self_attn.q_a_layernorm[layer])
        q = gemm(q_a, self_attn.q_b_proj[layer])
        kv_a = gemm(normed, self_attn.kv_a_proj_with_mqa[layer])
        (kv_latent, k_pe) = split(kv_a, [kv_lora_rank, qk_rope_head_dim])
        kv_latent = rmsnorm(kv_latent, self_attn.kv_a_layernorm[layer])
        # Absorbed: each head's query is its no-rope part through `embed_q` (its key
        # decompression folded in), then its rope part; the key is the token's latent then its
        # rope key, one kv head every query head shares, and the values are the key's latent
        # lanes.
        q_latent = head_matmul(q, self_attn.embed_q[layer])
        q_heads = reshape(q, [num_tokens * num_attention_heads, qk_nope_head_dim + qk_rope_head_dim])
        (q_nope, q_pe) = split(q_heads, [qk_nope_head_dim, qk_rope_head_dim])
        q_latent_heads = reshape(q_latent, [num_tokens * num_attention_heads, kv_lora_rank])
        q_heads = concat(q_latent_heads, q_pe)
        q = reshape(q_heads, [num_tokens, num_attention_heads * (kv_lora_rank + qk_rope_head_dim)])
        k = concat(kv_latent, k_pe)
        (q, k, kv_latent) = rope_append_interleaved(q, k, kv_latent, positions, rotary, kv_cache[layer])
        latent = attention(q, k, kv_latent, kv_cache[layer], block_table)
        attn = head_matmul(latent, self_attn.unembed_out[layer])
        hidden_states = add(gemm(attn, self_attn.o_proj[layer]), hidden_states)

        normed2 = rmsnorm(hidden_states, post_attention_layernorm[layer])
        routed = moe_block(normed2, mlp[layer])
        shared_y = gemm(
            silu(gemm(normed2, mlp.shared_expert.gate_proj[layer]))
            * gemm(normed2, mlp.shared_expert.up_proj[layer]),
            mlp.shared_expert.down_proj[layer],
        )
        mlp_out = add(routed, shared_y)
        hidden_states = add(mlp_out, hidden_states)
    normed = rmsnorm(hidden_states, shared_head.norm)
    # The target lends its lm_head, at the target's width: the head's rows are read at it, which
    # is its own width (a model compiles here only where the two are equal).
    lent = as_dim(normed, backbone_hidden_size)
    logits = gemm(lent, lm_head)
    return logits
