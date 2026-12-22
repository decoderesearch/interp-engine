# `thinkingmachines/Inkling-2-Mini` — cross-engine results

Every engine's capture of `thinkingmachines/Inkling-2-Mini`, point by point, against the `eager` reference on NVIDIA RTX PRO 6000 Blackwell Server Edition. Layers requested: 0, 24, 36, 47.

Generated from the `<engine>.json` files beside this one, which hold the same numbers with nothing rolled up; the summary table is in [the README](../../../../README.md).

### Engines

| engine | verdict | capture | dtype | version | agreed | differs | failed | not compared |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [interp-engine eager](eager.json) *(reference)* | ref | ok | bfloat16 | v1.16.0 | — | — | — | — |
| [interp-engine vllm](vllm.json) | ⚠️ | ok | bfloat16 | v1.16.0 | 59 | 6 | 0 | 9 |
| [interp-engine vllm-static](vllm-static.json) | ⚠️ | ok | bfloat16 | v1.16.0 | 58 | 6 | 0 | 8 |

### Point by point

✅ agrees · ⚠️ differs in value · ❌ structurally wrong, or the engine did not deliver it · 🐞 differs because the reference is wrong here, with an issue filed against it (`ref🐞` marks the reference's own column) · `ref` the reference produced this point (nothing scores it — it *is* the baseline) · `n/a` this engine declines the point · `no ref` the reference declined it · `—` no comparison here — the point is not asked of this engine, or it is listed under *Not compared* · † a waiver carried the pass (listed below)

| point<br>layer | interp-engine eager<br>[v1.16.0](eager.json) | interp-engine vllm<br>[v1.16.0](vllm.json) | interp-engine vllm-static<br>[v1.16.0](vllm-static.json) |
| --- | --- | --- | --- |
| `resid_post`<br>layer 0 | ref | ✅ | ✅ |
| `resid_post`<br>layer 24 | ref | ✅ | ✅ |
| `resid_post`<br>layer 36 | ref | ✅ | ✅ |
| `resid_post`<br>layer 47 | ref | ✅ | ✅ |
| `mlp_out`<br>layer 0 | ref | ✅ | ✅ |
| `mlp_out`<br>layer 24 | ref | ⚠️ | ⚠️ |
| `mlp_out`<br>layer 36 | ref | ✅ | ✅ |
| `mlp_out`<br>layer 47 | ref | ✅ | ✅ |
| `mlp_out_post`<br>layer 0 | ref | n/a | n/a |
| `mlp_out_post`<br>layer 24 | ref | n/a | n/a |
| `mlp_out_post`<br>layer 36 | ref | n/a | n/a |
| `mlp_out_post`<br>layer 47 | ref | n/a | n/a |
| `attn_out`<br>layer 0 | ref | ✅ | ✅ |
| `attn_out`<br>layer 24 | ref | ✅ | ✅ |
| `attn_out`<br>layer 36 | ref | ✅ | ✅ |
| `attn_out`<br>layer 47 | ref | ✅ | ✅ |
| `attn_out_post`<br>layer 0 | ref | n/a | n/a |
| `attn_out_post`<br>layer 24 | ref | n/a | n/a |
| `attn_out_post`<br>layer 36 | ref | n/a | n/a |
| `attn_out_post`<br>layer 47 | ref | n/a | n/a |
| `attn_in`<br>layer 0 | ref | ✅ | ✅ |
| `attn_in`<br>layer 24 | ref | ✅ | ✅ |
| `attn_in`<br>layer 36 | ref | ✅ | ✅ |
| `attn_in`<br>layer 47 | ref | ✅ | ✅ |
| `value`<br>layer 0 | ref | ✅ | ✅ |
| `value`<br>layer 24 | ref | ✅ | ✅ |
| `value`<br>layer 36 | ref | ✅ | ✅ |
| `value`<br>layer 47 | ref | ✅ | ✅ |
| `z`<br>layer 0 | ref | ✅ | ✅ |
| `z`<br>layer 24 | ref | ✅ | ✅ |
| `z`<br>layer 36 | ref | ✅ | ✅ |
| `z`<br>layer 47 | ref | ✅ | ✅ |
| `router_logits`<br>layer 0 | ref | ✅ | ✅ |
| `router_logits`<br>layer 24 | ref | ✅ | ✅ |
| `router_logits`<br>layer 36 | ref | ✅ | ✅ |
| `router_logits`<br>layer 47 | ref | ✅ | ✅ |
| `expert_indices`<br>layer 0 | ref | ✅ | ✅ |
| `expert_indices`<br>layer 24 | ref | ⚠️ | ⚠️ |
| `expert_indices`<br>layer 36 | ref | ✅ | ✅ |
| `expert_indices`<br>layer 47 | ref | ⚠️ | ⚠️ |
| `expert_weights`<br>layer 0 | ref | ✅ | ✅ |
| `expert_weights`<br>layer 24 | ref | ✅ | ✅ |
| `expert_weights`<br>layer 36 | ref | ✅ | ✅ |
| `expert_weights`<br>layer 47 | ref | ✅ | ✅ |
| `expert_act`<br>layer 0 | ref | ✅ | ✅ |
| `expert_act`<br>layer 24 | ref | ⚠️ | ⚠️ |
| `expert_act`<br>layer 36 | ref | ⚠️ | ⚠️ |
| `expert_act`<br>layer 47 | ref | ⚠️ | ⚠️ |
| `embeddings` | ref | ✅ | — |
| `final_norm` | ref | n/a | — |
| `attn_scores`<br>layer 0 | ref | ✅ | ✅ |
| `attn_scores`<br>layer 24 | ref | ✅ | ✅ |
| `attn_scores`<br>layer 36 | ref | ✅ | ✅ |
| `attn_scores`<br>layer 47 | ref | ✅ | ✅ |
| `q_in`<br>layer 0 | ref | ✅ | ✅ |
| `q_in`<br>layer 24 | ref | ✅ | ✅ |
| `q_in`<br>layer 36 | ref | ✅ | ✅ |
| `q_in`<br>layer 47 | ref | ✅ | ✅ |
| `k_in`<br>layer 0 | ref | ✅ | ✅ |
| `k_in`<br>layer 24 | ref | ✅ | ✅ |
| `k_in`<br>layer 36 | ref | ✅ | ✅ |
| `k_in`<br>layer 47 | ref | ✅ | ✅ |
| `v_in`<br>layer 0 | ref | ✅ | ✅ |
| `v_in`<br>layer 24 | ref | ✅ | ✅ |
| `v_in`<br>layer 36 | ref | ✅ | ✅ |
| `v_in`<br>layer 47 | ref | ✅ | ✅ |
| `q_message`<br>layer 24 | ref | ✅ | ✅ |
| `q_message`<br>layer 36 | ref | ✅ | ✅ |
| `k_message`<br>layer 24 | ref | ✅ | ✅ |
| `k_message`<br>layer 36 | ref | ✅ | ✅ |
| `v_message`<br>layer 24 | ref | ✅ | ✅ |
| `v_message`<br>layer 36 | ref | ✅ | ✅ |
| `mlp_message`<br>layer 24 | ref | ✅ | ✅ |
| `mlp_message`<br>layer 36 | ref | ✅ | ✅ |

### What differs

| engine | point | layer | verdict | cos | rel diff | max abs diff | why |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interp-engine vllm | `expert_act` | 24 | ⚠️ | 0.947449 | 0.323 | 4.375 | direction differs (cos 0.947449 below the `fused` gate of 0.98) |
| interp-engine vllm | `expert_act` | 36 | ⚠️ | 0.970088 | 0.2443 | 4.6562 | direction differs (cos 0.970088 below the `fused` gate of 0.98) |
| interp-engine vllm | `expert_act` | 47 | ⚠️ | 0.957724 | 0.293 | 4.1562 | direction differs (cos 0.957724 below the `fused` gate of 0.98) |
| interp-engine vllm | `expert_indices` | 24 | ⚠️ | 0.951923 | 0.3101 | 1 | direction differs (cos 0.951923 below the `fused` gate of 0.98) |
| interp-engine vllm | `expert_indices` | 47 | ⚠️ | 0.961538 | 0.2774 | 1 | direction differs (cos 0.961538 below the `fused` gate of 0.98) |
| interp-engine vllm | `mlp_out` | 24 | ⚠️ | 0.979364 | 0.2026 | 1.168 | direction differs (cos 0.979364 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_act` | 24 | ⚠️ | 0.947449 | 0.323 | 4.375 | direction differs (cos 0.947449 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_act` | 36 | ⚠️ | 0.970088 | 0.2443 | 4.6562 | direction differs (cos 0.970088 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_act` | 47 | ⚠️ | 0.957724 | 0.293 | 4.1562 | direction differs (cos 0.957724 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_indices` | 24 | ⚠️ | 0.951923 | 0.3101 | 1 | direction differs (cos 0.951923 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_indices` | 47 | ⚠️ | 0.961538 | 0.2774 | 1 | direction differs (cos 0.961538 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `mlp_out` | 24 | ⚠️ | 0.979364 | 0.2026 | 1.168 | direction differs (cos 0.979364 below the `fused` gate of 0.98) |

### Agrees on the tensor, not on every token

| engine | point | layer | cos | worst token's cos | which token | its rel diff |
| --- | --- | --- | --- | --- | --- | --- |
| interp-engine vllm | `expert_indices` | 36 | 0.980769 | 0.875 | 3 | 0.5 |
| interp-engine vllm | `expert_weights` | 24 | 0.986142 | 0.932376 | 11 | 0.3665 |
| interp-engine vllm | `expert_weights` | 36 | 0.992521 | 0.92164 | 7 | 0.3937 |
| interp-engine vllm | `expert_weights` | 47 | 0.98999 | 0.956404 | 12 | 0.2944 |
| interp-engine vllm | `mlp_out` | 36 | 0.983427 | 0.914042 | 7 | 0.4215 |
| interp-engine vllm | `mlp_out` | 47 | 0.993102 | 0.976049 | 12 | 0.2215 |
| interp-engine vllm-static | `expert_indices` | 36 | 0.980769 | 0.875 | 3 | 0.5 |
| interp-engine vllm-static | `expert_weights` | 24 | 0.986142 | 0.932376 | 11 | 0.3665 |
| interp-engine vllm-static | `expert_weights` | 36 | 0.992521 | 0.92164 | 7 | 0.3937 |
| interp-engine vllm-static | `expert_weights` | 47 | 0.98999 | 0.956404 | 12 | 0.2944 |
| interp-engine vllm-static | `mlp_out` | 36 | 0.983427 | 0.914042 | 7 | 0.4215 |
| interp-engine vllm-static | `mlp_out` | 47 | 0.993102 | 0.976049 | 12 | 0.2215 |

These cells pass: the scored cosine is over the whole tensor, and it clears the tier. The column beside it is the same measurement on the single worst token, and it does not -- so a reader who takes one token's activations out of this capture is not getting the agreement the verdict promises. Nothing here is re-scored on that number (the tiers were calibrated against whole-tensor metrics), but a sublayer point that warns while the residual around it passes is usually this, arriving where the massive coordinates are no longer there to average it away.

### Not compared

| point | layers | engines | why |
| --- | --- | --- | --- |
| `mlp_out_post` | 0, 24, 36, 47 | interp-engine vllm, interp-engine vllm-static | this engine declined the point |
| `attn_out_post` | 0, 24, 36, 47 | interp-engine vllm, interp-engine vllm-static | this engine declined the point |
| `final_norm` | — | interp-engine vllm | this engine declined the point |
