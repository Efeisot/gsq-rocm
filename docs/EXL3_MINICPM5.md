# MiniCPM5-15B-A2.5B in EXL3 on ROCm (gfx1200)

> Branch `exl3-minicpm5` adds `scripts/gsq_to_exl3_recipe.py`, which converts a GSQ
> compressed-tensors `config.json` into an EXL3 per-tensor recipe, plus `scripts/exl3_recipe.py`
> for policy/RCO-driven recipes.

Notes from quantizing `openbmb/MiniCPM5-15B-A2.5B` (15B total / 2.5B active MoE) to
ExLlamaV3's EXL3 format on an RX 9060 XT 16 GB (RDNA4, gfx1200), and from wiring the
RCO / GSQ bit-allocation tools into that pipeline.

## Why EXL3 for this model

| format | 4-bit size | 16 GB fit | notes |
|---|---|---|---|
| BF16 | ~30 GB | no | reference only |
| GGUF Q4_K_M | ~9.2 GB | yes, tight | llama.cpp only |
| **EXL3 4.0 bpw** | **~7.6 GB** | **yes, ~4 GB KV headroom** | native ROCm kernels, 6-bit head |
| EXL3 3.0 bpw | ~5.9 GB | very comfortable | long context |

EXL3 is not just a container: it runs QTIP trellis quantization with GPTQ/LDLQ
Hessians, and it accepts a **per-tensor recipe**, so a bit allocation produced by
GSQ or RCO can be deployed without retraining.

## Architecture findings

- `model_type` is `minicpm5_moe` (`MiniCPM5MoeForCausalLM`): 28 layers, hidden 2048,
  32 Q heads x 128, 2 KV heads, vocab 130560, 160 routed experts with top-16,
  one shared expert, `routed_scaling_factor=3.66`, gated attention.
- The checkpoint stores a **fused** `self_attn.q_proj.weight` of shape `[8192, 2048]`,
  ordered per head as `[q_head, gate_head]`. exllamav3's
  `Attention(..., interleaved_gate=True)` consumes exactly this layout, so no
  checkpoint preprocessing or permutation is needed.
- Router is DeepSeek-v3 style: sigmoid scores, top-16, renormalize, `*3.66`, plus
  `mlp.gate.e_score_correction_bias`. exllamav3's `BlockSparseMLP(router_type="ds3")`
  matches it; `n_group=1`/`topk_group=1`.
- Layer 0 is dense (`first_k_dense_replace=1`), the rest are sparse.
- Attention output is `float` and the gate uses `sigmoid`, both matching the reference.

## exllamav3 support added

`exllamav3/architecture/minicpm5_moe.py` registers `MiniCPM5MoEForCausalLM`:

- `MiniCPM5MoeConfig` reads the HF config, forces `norm_topk_prob`, derives
  `mlp_layer_types` from `first_k_dense_replace`.
- `MiniCPM5MoeModel` wires embedding, 28 `TransformerBlock`s, final norm and
  `lm_head`; attention uses `qmap="block.attn"`, experts use `qmap="block.mlp"`,
  `calibration_all_experts=True`.
- `default_chat_prompt` is ChatML (the HF template adds ` thinking` in the generation
  prompt; the runner does that explicitly).

## Validation

1. **Tiny synthetic model** (2 layers, 8 experts, hidden 256) built from the same
   `config.json` layout: exllamav3 forward vs an independent fp32 PyTorch reference
   (RMSNorm, NeoX RoPE, GQA, sigmoid gate, ds3 router, shared expert) -->
   **max abs diff 7.8e-4** on logits.
2. **End-to-end conversion smoke test** on that tiny model with a recipe: quantize,
   compile, load and generate. This exercises the same code path as the 15B run.
3. **Real 15B conversion and PPL** below.

## Bit policy

`configs/minicpm5-balanced-policy.yaml` is the default recommendation:

| module | bits | why |
|---|---|---|
| `lm_head` | 6 | vocab 130k, cheap relative to experts, sensitive |
| attention q/k/v/o | 5.0 | 2.5B active path, every token (4.5 is not a valid EXL3 rate) |
| routed experts gate/up/down | 4 / 4 / 4 | 13.5B of the weights; gate and up must share a width (fused kernel) |
| shared expert | 6 | one per layer, always active |
| layer-0 dense MLP | 6 | always active, small |
| embedding | 16 (bf16) | 130560 x 2048, keeps input exact |

Result: 4.07 bpw of quantized weights, ~7.6 GB on disk, ~4 GB left for KV cache
on a 16 GB card. `configs/exl3-low.yaml` (~3.1 bpw) and `configs/exl3-quality.yaml`
(~5.1 bpw) are the other two points on the curve.

## Converting

```bash
# 1. recipe from the HF index + policy
python scripts/exl3_recipe.py \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --policy configs/minicpm5-balanced-policy.yaml \
  --out work/recipe-balanced.yaml

# 2. convert (needs exllamav3 with the MiniCPM5 arch, ROCm torch, marisa-trie)
python /path/to/exllamav3/convert.py \
  -i /path/to/MiniCPM5-15B-A2.5B \
  -w work/conv-balanced \
  -o out/MiniCPM5-15B-A2.5B-exl3-4bpw \
  -rcp work/recipe-balanced.yaml -b 4 -hb 6 -eb 16 -d 0 -ss 4096
```

## Runtime gotchas (ROCm)

- `marisa-trie` is required by exllamav3's loader (`ModuleNotFoundError` at the very
  end of conversion otherwise). Install it into the same Python that runs conversion.
- Construct `Cache(model, ...)` **before** `model.load()`; the generator asserts this.
- Do not pass `reserve_per_device` together with `device="cuda:0"`; that combination
  is for multi-GPU splitting and asserts.
- First run compiles Triton kernels for the quantized GEMMs; it is slow once, then
  cached in `~/.triton`.

## GSQ -> EXL3

GSQ (compressed-tensors) decides bitwidths during training. `scripts/gsq_to_exl3_recipe.py`
reads the resulting `config.json`, maps `config_groups[].targets` (`Linear`, `re:...`, or
exact module names) onto the checkpoint's tensor names, and writes an EXL3 recipe:

```bash
python scripts/gsq_to_exl3_recipe.py \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --gsq-config /path/to/gsq-output/config.json \
  --out work/recipe-gsq.yaml
```

EXL3 has its own codebook, so GSQ's group size and integer packing are not carried
over; only the per-module bit decision is.

## RCO -> EXL3

RCO's `--save-json` output contains `assignment`, keyed by full module name
(`model.layers.7.mlp.experts.42.down_proj`). That is already the key space EXL3
recipes use. `scripts/exl3_recipe.py --rco-json assignment.json` applies it directly
(exact module match wins over the policy rules; per-layer aggregation is only a
fallback for coarser assignment files).

## Drafter (implemented)

`MiniCPM5-15B-A2.5B-DSpark` is a 0.43B / 5-layer block drafter (818 MB BF16): block size 7,
target hidden taps `[1, 7, 13, 19, 25]`, a 256-rank markov head, a confidence head. It is a
DSpark variant of z-lab's DFlash, so `exllamav3/architecture/dflash.py` was extended rather than
adding a new runtime:

- `crop_first` (default `true`): DFlash drops the first block row, DSpark trains every row as a
  prediction and keeps it, so the block is `block_size` drafts per forward. The new knob sets
  `default_draft_size` and a `draft_crop_first` capability that `Generator` honours.
- markov head: `lm_head_argmax` became a 7-step argmax where position *i* adds
  `markov_w2 @ markov_w1[token_{i-1}]` (130560 x 256 by 256 x 130560) to the shared-head logits,
  seeded with the anchor token (`draft_anchor_ids`). Without it acceptance was 10 of 324 drafts.

Deployment: a config dir with `architectures: ["DFlashDraftModel"]`, `tap_shift: 0`,
`is_causal: false`, `crop_first: false` and a symlink to the BF16 weights; `--draft <dir>`.

Greedy, 120-token Turkish prompt, 192 new tokens, same prompt for every row:

| block size | verify rows | accepted/round | round | decode |
|---|---|---|---|---|
| no draft | 1 | - | 8.9 ms | 111.9 tok/s |
| 3 | 4 | 1.67 | 15 ms | 116.1 tok/s |
| 4 | 5 | 3.09 | 36 ms | 112.5 tok/s |
| 5 | 6 | 3.57 | 40 ms | 115.4 tok/s |
| 6 | 7 | 4.33 | 42 ms | 125.9 tok/s |
| **7** | **8** | **4.82** | **44 ms** | **131.2 tok/s (+17%)** |

Acceptance is prompt-dependent: on the synthetic "quick brown fox" benchmark prompt the same
drafter accepts 1.9 per round and the option *loses* (74 vs 111 tok/s), so `--draft` stays opt-in.
Block 3 (4 verify rows) reproduces greedy non-draft output token for token; block 7 does not,
because an 8-row verification forward rounds differently from the 1-row decode kernel.

## ROCm kernel findings

- The fused RDNA MoE decode path (`run_bszN_rdna` -> `exl3_moe_dec_dot`) requires
  `2 * bsz * top_k <= 128`. With `top_k = 16` that is 4 verification rows, i.e. block size 3.
- Relaxing that guard to `2 * S <= 256` (plus a larger `moe1_temp_hidden` so the scratch check
  passes) makes 5-8 row verification take the fused path: 13 ms less per round, but the logits no
  longer match the 1-row path (first-position acceptance 0.94 -> 0.87, overall 4.6 -> 3.2 accepted
  per round) and the gain disappears. Reverted; not carried in the branch.
- 5+ row verification therefore runs `exl3_moe_coop_a/b` at ~26 ms per 8-row forward, and that is
  what caps block-7 speculative decoding at ~131 tok/s.

## Measured on the test machine

| model | bits | size | load | PPL (wiki2) |
|---|---|---|---|---|
| BF16 | 16 | 30 GB | not run (does not fit) | reference |
| EXL3 balanced | 4.07 | 7.62 GiB | 1.5 s | 9.5150 |
| EXL3 low | 3.03 | ~6.3 GB | not converted | - |

Runtime on the RX 9060 XT (gfx1200), 4096 ctx: prefill **2948 tok/s** at a 1152-token prompt
(3370 tok/s at 2048), decode **111.6 tok/s**, VRAM 10.45 GB, load 1.5 s + 2.2 s kernel warmup.
For reference, the same model and prompt in Unsloth/llama.cpp: 2438 tok/s prefill, 114.2 decode.
With the DSpark drafter (opt-in, block 7): 131.2 tok/s decode.

Per-module reconstruction error (`rfn`, `cos`, `sqnr`) is printed by
`convert.py` for every Linear and is the cheapest RCO-style signal for tuning a
recipe: modules with high `rfn` at 4 bpw are the first candidates for +0.5 bit.

Mean Hessian-weighted `proxy_err` observed while converting the balanced recipe
(13 layers, the trend is flat across depth):

| module | bits | mean proxy_err |
|---|---|---|
| attention q / k | 5.0 | 0.00003 |
| attention o / v | 5.0 | 0.00024 |
| routed expert gate | 4.0 | 0.00199 |
| routed expert up | 4.0 | 0.00276 |
| routed expert down | 4.0 | 0.00395 |
| shared expert (all three) | 6.0 | 0.00005-0.00012 |

`down_proj` is the most sensitive expert tensor, which is why the quality recipe
gives it 5 bits while keeping gate/up at 4 (they must match each other) and why
the low recipe keeps down above gate/up. A full RCO search over all 15B tensors
was not run: the measured `proxy_err` and the layer-level RCO policy were enough
to fix this recipe, and `--rco-json` is there for a real assignment later.
