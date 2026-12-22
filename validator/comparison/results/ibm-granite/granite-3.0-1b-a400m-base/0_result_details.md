# `ibm-granite/granite-3.0-1b-a400m-base` — cross-engine results

Every engine's capture of `ibm-granite/granite-3.0-1b-a400m-base`, point by point, against the `eager` reference on NVIDIA RTX PRO 6000 Blackwell Server Edition. Layers requested: 0, 12, 18, 23.

Generated from the `<engine>.json` files beside this one, which hold the same numbers with nothing rolled up; the summary table is in [the README](../../../../README.md).

### Engines

| engine | verdict | capture | dtype | version | agreed | differs | failed | not compared |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [interp-engine eager](eager.json) *(reference)* | ref | ok | float32 | v1.16.0 | — | — | — | — |
| [interp-engine vllm](vllm.json) | ⚠️ | ok | bfloat16 | v1.16.0 | 57 | 1 | 0 | 0 |
| [interp-engine vllm-static](vllm-static.json) | ⚠️ | ok | bfloat16 | v1.16.0 | 55 | 1 | 0 | 0 |
| [tlens_v2](tlens_v2.json) | [unsupported](https://github.com/TransformerLensOrg/TransformerLens/issues/1648) | skip: ValueError: ibm-granite/granite-3.0-1b-a400m-base not found. Valid official model names (excl aliases): ['01-ai/Yi-34B', '01-ai/Yi-34B-Chat', '01-ai/Yi-6B', '01-ai/Yi-6B-Chat', 'a… | float32 | v3.8.1 | 0 | 0 | 0 | 32 |
| [tlens_v3](tlens_v3.json) | [✅](https://github.com/TransformerLensOrg/TransformerLens/issues/1648) | ok | float32 | v3.8.1 | 32 | 0 | 0 | 8 |
| [nnsight](nnsight.json) | ✅ | ok | float32 | v0.7.0 | 20 | 0 | 0 | 8 |

### Point by point

✅ agrees · ⚠️ differs in value · ❌ structurally wrong, or the engine did not deliver it · 🐞 differs because the reference is wrong here, with an issue filed against it (`ref🐞` marks the reference's own column) · `ref` the reference produced this point (nothing scores it — it *is* the baseline) · `n/a` this engine declines the point · `no ref` the reference declined it · `—` no comparison here — the point is not asked of this engine, or it is listed under *Not compared* · † a waiver carried the pass (listed below)

| point<br>layer | interp-engine eager<br>[v1.16.0](eager.json) | interp-engine vllm<br>[v1.16.0](vllm.json) | interp-engine vllm-static<br>[v1.16.0](vllm-static.json) | tlens_v3<br>[v3.8.1](tlens_v3.json) | nnsight<br>[v0.7.0](nnsight.json) |
| --- | --- | --- | --- | --- | --- |
| `resid_post`<br>layer 0 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_post`<br>layer 12 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_post`<br>layer 18 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_post`<br>layer 23 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_mid`<br>layer 0 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_mid`<br>layer 12 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_mid`<br>layer 18 | ref | ✅ | ✅ | ✅ | ✅ |
| `resid_mid`<br>layer 23 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_out`<br>layer 0 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_out`<br>layer 12 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_out`<br>layer 18 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_out`<br>layer 23 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_out_post`<br>layer 0 | ref | ✅ | ✅ | ✅ | — |
| `mlp_out_post`<br>layer 12 | ref | ✅ | ✅ | ✅ | — |
| `mlp_out_post`<br>layer 18 | ref | ✅ | ✅ | ✅ | — |
| `mlp_out_post`<br>layer 23 | ref | ✅ | ✅ | ✅ | — |
| `attn_out`<br>layer 0 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_out`<br>layer 12 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_out`<br>layer 18 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_out`<br>layer 23 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_out_post`<br>layer 0 | ref | ✅ | ✅ | ✅ | — |
| `attn_out_post`<br>layer 12 | ref | ✅ | ✅ | ✅ | — |
| `attn_out_post`<br>layer 18 | ref | ✅ | ✅ | ✅ | — |
| `attn_out_post`<br>layer 23 | ref | ✅ | ✅ | ✅ | — |
| `attn_in`<br>layer 0 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_in`<br>layer 12 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_in`<br>layer 18 | ref | ✅ | ✅ | ✅ | ✅ |
| `attn_in`<br>layer 23 | ref | ✅ | ✅ | ✅ | ✅ |
| `mlp_in`<br>layer 0 | ref | — | — | ✅ | — |
| `mlp_in`<br>layer 12 | ref | — | — | ✅ | — |
| `mlp_in`<br>layer 18 | ref | — | — | ✅ | — |
| `mlp_in`<br>layer 23 | ref | — | — | ✅ | — |
| `mlp_pre`<br>layer 0 | n/a | — | — | no ref | — |
| `mlp_pre`<br>layer 12 | n/a | — | — | no ref | — |
| `mlp_pre`<br>layer 18 | n/a | — | — | no ref | — |
| `mlp_pre`<br>layer 23 | n/a | — | — | no ref | — |
| `mlp_act`<br>layer 0 | n/a | — | — | no ref | — |
| `mlp_act`<br>layer 12 | n/a | — | — | no ref | — |
| `mlp_act`<br>layer 18 | n/a | — | — | no ref | — |
| `mlp_act`<br>layer 23 | n/a | — | — | no ref | — |
| `value`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `value`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `value`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `value`<br>layer 23 | ref | ✅ | ✅ | — | — |
| `z`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `z`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `z`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `z`<br>layer 23 | ref | ✅ | ✅ | — | — |
| `router_logits`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `router_logits`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `router_logits`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `router_logits`<br>layer 23 | ref | ✅ | ✅ | — | — |
| `expert_indices`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `expert_indices`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `expert_indices`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `expert_indices`<br>layer 23 | ref | ⚠️ | ⚠️ | — | — |
| `expert_weights`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `expert_weights`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `expert_weights`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `expert_weights`<br>layer 23 | ref | ✅ | ✅ | — | — |
| `expert_act`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `expert_act`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `expert_act`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `expert_act`<br>layer 23 | ref | ✅ | ✅ | — | — |
| `embeddings` | ref | ✅ | — | — | — |
| `final_norm` | ref | ✅ | — | — | — |
| `attn_scores`<br>layer 0 | ref | ✅ | ✅ | — | — |
| `attn_scores`<br>layer 12 | ref | ✅ | ✅ | — | — |
| `attn_scores`<br>layer 18 | ref | ✅ | ✅ | — | — |
| `attn_scores`<br>layer 23 | ref | ✅ | ✅ | — | — |

Not in this table: tlens_v2 (unsupported) — captured nothing for this checkpoint, for the reason in the table above.

### What differs

| engine | point | layer | verdict | cos | rel diff | max abs diff | why |
| --- | --- | --- | --- | --- | --- | --- | --- |
| interp-engine vllm | `expert_indices` | 23 | ⚠️ | 0.975 | 0.2236 | 1 | direction differs (cos 0.975 below the `fused` gate of 0.98) |
| interp-engine vllm-static | `expert_indices` | 23 | ⚠️ | 0.975 | 0.2236 | 1 | direction differs (cos 0.975 below the `fused` gate of 0.98) |

### Agrees on the tensor, not on every token

| engine | point | layer | cos | worst token's cos | which token | its rel diff |
| --- | --- | --- | --- | --- | --- | --- |
| interp-engine vllm | `expert_act` | 23 | 0.98103 | 0.950441 | 1 | 0.313 |
| interp-engine vllm | `expert_weights` | 23 | 0.995968 | 0.947739 | 1 | 0.3235 |
| interp-engine vllm-static | `expert_act` | 23 | 0.98103 | 0.950441 | 1 | 0.313 |
| interp-engine vllm-static | `expert_weights` | 23 | 0.995968 | 0.947739 | 1 | 0.3235 |

These cells pass: the scored cosine is over the whole tensor, and it clears the tier. The column beside it is the same measurement on the single worst token, and it does not -- so a reader who takes one token's activations out of this capture is not getting the agreement the verdict promises. Nothing here is re-scored on that number (the tiers were calibrated against whole-tensor metrics), but a sublayer point that warns while the residual around it passes is usually this, arriving where the massive coordinates are no longer there to average it away.

### Not compared

| point | layers | engines | why |
| --- | --- | --- | --- |
| `mlp_pre` | 0, 12, 18, 23 | nnsight | neither engine captured it |
| `mlp_pre` | 0, 12, 18, 23 | tlens_v3 | the `eager` reference declined the point, so there is nothing to score against — sparse block: a routed MLP has no single pre-activation or gate: each expert has its own, and the families that fuse their expert banks have no module boundary at either. eager refuses the point rather than returning one expert's tensor under a whole-layer name; TransformerLens 3's bridge returns the fused bank's, which is a different quantity |
| `mlp_act` | 0, 12, 18, 23 | nnsight | neither engine captured it |
| `mlp_act` | 0, 12, 18, 23 | tlens_v3 | the `eager` reference declined the point, so there is nothing to score against — sparse block: a routed MLP has no single pre-activation or gate: each expert has its own, and the families that fuse their expert banks have no module boundary at either. eager refuses the point rather than returning one expert's tensor under a whole-layer name; TransformerLens 3's bridge returns the fused bank's, which is a different quantity |
