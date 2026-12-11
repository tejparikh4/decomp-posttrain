"""Verifiable composite reward functions for TRL GRPOTrainer and evaluation.

Reward components (configurable via `RewardWeights` / `configs/default.yaml`):
1. `format_valid` (+0.15): Closed `<think>...</think>` + single ```c ... ``` block
   (mild penalty if think trace rambles past soft char budget).
2. `compiles` (+0.30): Compiles cleanly in our sandboxed C verifier.
3. `passes_tests` (+1.00): Proportional to unit-test pass rate (`passed / total`).
4. `readability_bonus` (+0.25, gated on compiling): Penalizes leftover Ghidra
   artifacts (`uVar*`, `param_*`, `FUN_*`, raw offset casts, `goto` soup) so
   GRPO cannot reward-hack by echoing messy pseudo-C.

Inline assembly attempts (`asm(...)` / `__asm__`) are explicitly blocked and
receive zero compile/test/readability credit.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Sequence

from decomp_posttrain.prompts import ParsedResponse, parse_model_output
from decomp_posttrain.verifier import (
    VerifyConfig,
    VerifyResult,
    has_inline_asm,
    verify_batch,
)

# Ghidra placeholder identifiers (e.g., FUN_00401180, param_1, uVar2, iVar1, local_18)
_GHIDRA_IDENT_RE = re.compile(
    r"\b(?:FUN_[0-9a-fA-F]+|LAB_[0-9a-fA-F]+|DAT_[0-9a-fA-F]+|"
    r"param_\d+|[a-z]{1,2}Var\d+|local_[0-9a-fA-F]+|extraout_\w+|in_[A-Z0-9]{2,4})\b"
)

# Ghidra non-standard pseudo-types & intrinsic macros
_GHIDRA_TYPE_RE = re.compile(
    r"\b(?:undefined[1248]?|CONCAT\d+|SUB\d+|ZEXT\d+|SEXT\d+|CARRY\d+|SBORROW\d+)\b"
)

# Raw byte-offset pointer casts like `*(int *)(ptr + 0x10)` or `*(long *)(lVar2 + 8)`
_RAW_OFFSET_CAST_RE = re.compile(
    r"\*\s*\([^)]+\*\)\s*\([^)]*[+-]\s*(?:0x[0-9a-fA-F]+|\d+)\s*\)"
)

_GOTO_RE = re.compile(r"\bgoto\b")


@dataclass(frozen=True)
class RewardWeights:
    """Weights controlling the composite RLVR reward."""

    format_valid: float = 0.15
    compiles: float = 0.30
    passes_tests: float = 1.00
    readability_bonus: float = 0.25
    require_think: bool = True
    max_think_chars: int = 2400
    overlong_think_penalty: float = 0.10


@dataclass(frozen=True)
class RewardBreakdown:
    """Detailed per-component reward breakdown for logging and debugging."""

    format_reward: float
    compile_reward: float
    test_reward: float
    readability_reward: float
    readability_raw: float
    total_reward: float
    parsed: ParsedResponse
    verify: VerifyResult


def score_c_readability(c_code: str | None) -> float:
    """Score clean C readability in [0.0, 1.0] by penalizing Ghidra artifacts."""
    if not c_code or not c_code.strip():
        return 0.0
    if has_inline_asm(c_code):
        return 0.0

    score = 1.0

    # Penalize each distinct Ghidra artifact occurrence (capped per category)
    ghidra_idents = len(_GHIDRA_IDENT_RE.findall(c_code))
    score -= min(0.55, 0.12 * ghidra_idents)

    ghidra_types = len(_GHIDRA_TYPE_RE.findall(c_code))
    score -= min(0.40, 0.15 * ghidra_types)

    raw_casts = len(_RAW_OFFSET_CAST_RE.findall(c_code))
    score -= min(0.35, 0.12 * raw_casts)

    # Allow 1 goto (common C error-cleanup idiom); penalize goto soup (2+)
    gotos = len(_GOTO_RE.findall(c_code))
    if gotos > 1:
        score -= min(0.30, 0.10 * (gotos - 1))

    return round(max(0.0, min(1.0, score)), 4)


def compute_reward_breakdown(
    completion_text: str,
    verify_result: VerifyResult,
    parsed: ParsedResponse | None = None,
    weights: RewardWeights | None = None,
    prompt_ends_with_think: bool = False,
) -> RewardBreakdown:
    """Combine format, compile, unit-test, and readability signals into one reward."""
    w = weights or RewardWeights()
    p = parsed or parse_model_output(
        completion_text, prompt_ends_with_think=prompt_ends_with_think
    )

    # 1. Format reward (with soft penalty for rambling think traces)
    if p.is_format_valid(require_think=w.require_think):
        fmt_r = w.format_valid
        if p.trailing_text_len > 20:
            fmt_r *= 0.5
        if w.require_think and p.think_text and len(p.think_text) > w.max_think_chars:
            excess_ratio = min(
                1.0, (len(p.think_text) - w.max_think_chars) / max(1, w.max_think_chars)
            )
            fmt_r = max(0.0, fmt_r - w.overlong_think_penalty * excess_ratio)
    else:
        fmt_r = 0.0

    # 2. Compile & 3. Functional test rewards (blocked if inline assembly cheat)
    if verify_result.rejected_inline_asm:
        comp_r = 0.0
        test_r = 0.0
        read_raw = 0.0
        read_r = 0.0
    else:
        comp_r = w.compiles if verify_result.compiled else 0.0
        test_r = w.passes_tests * verify_result.test_pass_rate if verify_result.compiled else 0.0
        read_raw = score_c_readability(p.c_code)
        # Gate readability bonus on compiling so broken pretty C cannot outscore working C
        read_r = (w.readability_bonus * read_raw) if verify_result.compiled else 0.0

    total = round(fmt_r + comp_r + test_r + read_r, 4)
    return RewardBreakdown(
        format_reward=round(fmt_r, 4),
        compile_reward=round(comp_r, 4),
        test_reward=round(test_r, 4),
        readability_reward=round(read_r, 4),
        readability_raw=read_raw,
        total_reward=total,
        parsed=p,
        verify=verify_result,
    )


def _extract_completion_text(item: Any) -> str:
    """Support both TRL plain-string completions and chat-message list completions."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        first = item[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
    if isinstance(item, dict) and "content" in item:
        return str(item["content"])
    return str(item)


def score_completions_batch(
    completions: Sequence[Any],
    external_defs: Sequence[str | None],
    test_harness: Sequence[str | None],
    weights: RewardWeights | None = None,
    verify_config: VerifyConfig | None = None,
    prompt_ends_with_think: bool = False,
) -> list[RewardBreakdown]:
    """Parse, sandbox-verify in parallel, and score a batch of GRPO completions."""
    texts = [_extract_completion_text(c) for c in completions]
    parsed_list = [
        parse_model_output(t, prompt_ends_with_think=prompt_ends_with_think)
        for t in texts
    ]
    c_candidates = [p.c_code for p in parsed_list]

    verify_results = verify_batch(
        candidates=c_candidates,
        external_defs_list=external_defs,
        test_harnesses=test_harness,
        config=verify_config,
    )

    return [
        compute_reward_breakdown(
            completion_text=t,
            verify_result=vr,
            parsed=p,
            weights=weights,
            prompt_ends_with_think=prompt_ends_with_think,
        )
        for t, vr, p in zip(texts, verify_results, parsed_list)
    ]


def make_grpo_reward_func(
    weights: RewardWeights | None = None,
    verify_config: VerifyConfig | None = None,
    prompt_ends_with_think: bool = False,
) -> Callable[..., list[float]]:
    """Build a reward callable matching TRL `GRPOTrainer(reward_funcs=[...])`."""
    w = weights or RewardWeights()
    vcfg = verify_config or VerifyConfig()

    def decompile_rlvr_reward(
        completions: Sequence[Any],
        external_defs: Sequence[str | None] | None = None,
        test_harness: Sequence[str | None] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        ext = list(external_defs) if external_defs is not None else [None] * n
        harnesses = list(test_harness) if test_harness is not None else [None] * n
        breakdowns = score_completions_batch(
            completions=completions,
            external_defs=ext,
            test_harness=harnesses,
            weights=w,
            verify_config=vcfg,
            prompt_ends_with_think=prompt_ends_with_think,
        )
        return [b.total_reward for b in breakdowns]

    return decompile_rlvr_reward
