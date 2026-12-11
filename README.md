# decomp-posttrain

Post-training **Qwen3-8B** on Google Colab Pro (A100/L4) with **SFT + GRPO (RLVR)** to decompile x86-64 binaries into clean, compilable, functionally equivalent C using **hybrid inputs (normalized assembly + Ghidra pseudo-C)** with multi-mode input dropout.

## Architecture Overview
- **Base model:** `Qwen/Qwen3-8B` (runs locally on Apple M2 16 GB at `Q4_K_M` after export)
- **Modes:** `hybrid` (ASM + Ghidra), `ghidra_only`, and `asm_only`
- **Training:** Stage 1 SFT (dual-mode `/no_think` + rejection-sampled `/think` cold start) -> Stage 2 GRPO with sandboxed `gcc` + unit-test + readability rewards
- **Eval:** Strictly held-out `LLM4Binary/decompile-eval` (`humaneval`, `mbpp`, `github2025`) + `jordiae/exebench` (`test_real`)

See [PLAN.md](PLAN.md) for the full design spec and [configs/default.yaml](configs/default.yaml) for all hyperparameters.

## Repository Layout
```text
decomp-posttrain/
├── configs/default.yaml       # Model, data, SFT, GRPO, and reward config
├── src/decomp_posttrain/      # Normalizer, prompt templates, verifier, rewards
├── eval/                      # Frozen held-out evaluation harness & scorecards
├── notebooks/                 # Google Colab Pro notebooks (baseline, SFT, GRPO, export)
├── ghidra_plugin/             # Local Ghidra / CLI demo backed by Q4_K_M on Apple Silicon
├── tests/                     # Local unit tests (run on Mac before burning Colab GPU)
└── PLAN.md                    # Architectural spec & phased roadmap
```

## Benchmark Scorecard (Held-Out — To Be Filled)

| Checkpoint | Mode | `decompile-eval` (`github2025`) Comp / Exec | `humaneval` (`O0`–`O3`) Exec | `exebench` (`test_real`) Exec |
| :--- | :--- | :---: | :---: | :---: |
| Base `Qwen3-8B` | ASM-only | _TBD_ | _TBD_ | _TBD_ |
| Base `Qwen3-8B` | Ghidra-only | _TBD_ | _TBD_ | _TBD_ |
| Base `Qwen3-8B` | Hybrid | _TBD_ | _TBD_ | _TBD_ |
| `+ Stage 1 SFT` | Hybrid | _TBD_ | _TBD_ | _TBD_ |
| `+ Stage 2 GRPO (RLVR)` | Hybrid | _TBD_ | _TBD_ | _TBD_ |
