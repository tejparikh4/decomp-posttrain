# decomp-posttrain: Architecture & Phased Plan

## Locked Design Choices
- **Base Model:** `Qwen/Qwen3-8B` (Apache 2.0, native `<think>` / `/no_think` dual mode; runs locally at `Q4_K_M` on Apple M2 16 GB; trains via Unsloth LoRA/QLoRA on Colab Pro A100/L4).
- **Input Modes (with Input Dropout):**
  1. `hybrid` (50%): Normalized x86-64 assembly + Ghidra pseudo-C
  2. `ghidra_only` (30%): Ghidra pseudo-C only
  3. `asm_only` (20%): Normalized x86-64 assembly only
- **Output Format:** Brief `<think>...</think>` reasoning trace (tracing registers, signedness, struct offsets, control flow) followed by a single clean ```c ... ``` block.

---

## Key Post-Training Insight: Preserving Qwen3 `<think>` Across SFT -> GRPO
Public datasets (`decompile-ghidra-100k`, `decompile-bench`) contain clean C targets **without** `<think>` traces. Naive SFT on them with `enable_thinking=True` would teach Qwen3 to emit empty `<think>` blocks and hurt GRPO reasoning.

We solve this cleanly using Qwen3's native dual-mode chat template:
1. **Stage 1a — Direct-Mode SFT (`enable_thinking=False`):** Train on deduplicated `decompile-ghidra-100k` + `decompile-bench` (+ compiled hybrid pairs) using Qwen3's `/no_think` template. This injects massive assembly/Ghidra knowledge without erasing `<think>` capability.
2. **Stage 1b — Cold-Start Rejection-Sampling SFT (`enable_thinking=True`):** Sample `Qwen3-8B` (or Stage 1a checkpoint) with thinking enabled on ExeBench train prompts, keep ~2k–3k short traces (`<= 512` think tokens) that **compile and pass unit tests**, and mix them into SFT.
3. **Stage 2 — GRPO / RLVR (`enable_thinking=True`):** Run Unsloth + TRL + vLLM GRPO on 2k–4k difficulty-filtered ExeBench train functions (`10%–80%` pass rate) with our sandboxed compiler + unit-test + readability reward.

---

## Verifiable Reward Design (GRPO)
Every rollout is scored deterministically inside a sandboxed subprocess (`ulimit` memory/CPU caps + hard timeouts):
1. **Format reward (`+0.15`):** Properly closed `<think>...</think>` + extractable C code block (small penalty if think trace rambles past budget).
2. **Compile reward (`+0.30`):** Compiles cleanly with `gcc` against the function's required type/header harness.
3. **Functional equivalence reward (`+1.00`, proportional partial credit):** Passes the ExeBench I/O test suite (`passed / total`).
4. **Readability & idiom bonus (`+0.25`, gated on compiling):** Penalizes leftover Ghidra artifacts (`FUN_`, `uVar`, `iVar`, `param_1`, raw `goto` soup, raw pointer-cast arithmetic) so GRPO cannot reward-hack by echoing messy pseudo-C.

---

## Strictly Held-Out Evaluation & Ablation Matrix
**Never used in training or prompt tuning:**
- `LLM4Binary/decompile-eval`: `humaneval`, `mbpp`, **`github2025`** (post-2025 repos, anti-leakage)
- `jordiae/exebench`: fixed 300-function slice of `test_real`

All training data is deduplicated against eval via normalized AST/whitespace hashing + repo/file check.

**Target Ablation Table (Resume / Model Card):**
- Models: `Base Qwen3-8B` -> `+ SFT` -> `+ SFT + GRPO (RLVR)`
- Modes: `ASM-only` vs `Ghidra-only` vs `Hybrid (ASM + Ghidra)`
- Optimization levels: `-O0`, `-O1`, `-O2`, `-O3`
- Metrics: **Re-compilability (%)**, **Re-executability Pass@1 (%)**, **Readability Score**

---

## Phased Milestones
- [x] **Phase 0:** Repo scaffold, config, and locked architectural spec.
- [ ] **Phase 1:** Symbolic x86-64 assembly normalizer + prompt formatter + sandboxed `gcc` verifier & reward functions (built & unit-tested locally).
- [ ] **Phase 2:** Frozen eval harness + Colab baseline notebook -> record **Before** scorecard.
- [ ] **Phase 3:** Dataset builder (dedup + hybrid pairing + RFT `<think>` cold-start) + Stage 1 SFT Colab notebook -> record **After SFT** scorecard.
- [ ] **Phase 4:** Stage 2 GRPO (RLVR) Colab A100 notebook + reward-shaping ablations -> record **After GRPO** scorecard.
- [ ] **Phase 5:** Merge & export `Q4_K_M` GGUF, Hugging Face model card, and local Apple M2 CLI / Ghidra script demo.
