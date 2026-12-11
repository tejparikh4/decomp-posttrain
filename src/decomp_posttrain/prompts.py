"""Multi-mode prompt builder (with input dropout) and Qwen3 output parser.

Supports three decompilation input modes:
- `hybrid`: Normalized x86-64 assembly + Ghidra pseudo-C
- `ghidra_only`: Ghidra pseudo-C only
- `asm_only`: Normalized x86-64 assembly only

Also parses Qwen3 `<think>...</think>` reasoning traces and fenced C blocks,
handling both full assistant turns and TRL/vLLM completions where the chat
template already prefixed the opening `<think>` tag in the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Literal, Mapping

InputMode = Literal["hybrid", "ghidra_only", "asm_only"]

DEFAULT_DROPOUT_WEIGHTS: dict[InputMode, float] = {
    "hybrid": 0.50,
    "ghidra_only": 0.30,
    "asm_only": 0.20,
}

_SYSTEM_PROMPT_BASE = (
    "You are an expert reverse engineer and C systems programmer. "
    "Decompile the provided binary function into clean, idiomatic, compilable C "
    "that preserves exact functional semantics, signedness, and memory layout.\n"
    "Rules:\n"
    "- Eliminate decompiler artifacts (e.g., `uVar*`, `param_*`, `FUN_*`, redundant casts, `goto` soup).\n"
    "- Use clear semantic names for local variables and helpers.\n"
    "- Do not invent unavailable headers or undefined symbols.\n"
    "- Output the final C implementation inside a single ```c ... ``` code block with no trailing commentary."
)

_REASONING_NUDGE = (
    "\n- Keep your reasoning concise: identify calling convention/arguments, "
    "types/signedness, struct byte offsets, and control flow, then emit the C block."
)

# Matches fenced code blocks: ```c ... ```, ```cpp ... ```, or plain ``` ... ```
_FENCED_CODE_RE = re.compile(
    r"```(?:c|C|cpp|c\+\+)?[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)

# Matches explicit <think>...</think>
_FULL_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass(frozen=True)
class ParsedResponse:
    """Structured result extracted from a model completion."""

    think_text: str | None
    has_closed_think: bool
    c_code: str | None
    num_code_blocks: int
    trailing_text_len: int

    def is_format_valid(self, require_think: bool = True) -> bool:
        """Return True if output follows the strict expected contract."""
        if not self.c_code or self.num_code_blocks != 1:
            return False
        if require_think:
            return self.has_closed_think and bool(self.think_text and self.think_text.strip())
        return True


def sample_input_mode(
    has_asm: bool,
    has_ghidra: bool,
    rng: random.Random | None = None,
    weights: Mapping[InputMode, float] | None = None,
) -> InputMode:
    """Choose an input mode applying multi-mode input dropout when both inputs exist."""
    if not has_asm and not has_ghidra:
        raise ValueError("At least one of `has_asm` or `has_ghidra` must be True.")
    if has_asm and not has_ghidra:
        return "asm_only"
    if has_ghidra and not has_asm:
        return "ghidra_only"

    w = weights or DEFAULT_DROPOUT_WEIGHTS
    modes: list[InputMode] = ["hybrid", "ghidra_only", "asm_only"]
    probs = [float(w[m]) for m in modes]
    total = sum(probs)
    if total <= 0:
        raise ValueError("Input dropout weights must sum to a positive number.")

    picker = rng or random.Random()
    r = picker.random() * total
    acc = 0.0
    for mode, p in zip(modes, probs):
        acc += p
        if r <= acc:
            return mode
    return modes[-1]


def build_system_prompt(enable_thinking: bool = True) -> str:
    """Return the system prompt for reasoning or direct-C mode."""
    if enable_thinking:
        return _SYSTEM_PROMPT_BASE + _REASONING_NUDGE
    return _SYSTEM_PROMPT_BASE


def build_user_prompt(
    asm: str | None = None,
    ghidra_c: str | None = None,
    mode: InputMode | None = None,
    external_defs: str | None = None,
    target_func_name: str | None = None,
) -> str:
    """Format the user message for `hybrid`, `ghidra_only`, or `asm_only` mode."""
    has_asm = bool(asm and asm.strip())
    has_ghidra = bool(ghidra_c and ghidra_c.strip())

    resolved_mode: InputMode
    if mode is not None:
        resolved_mode = mode
    elif has_asm and has_ghidra:
        resolved_mode = "hybrid"
    elif has_ghidra:
        resolved_mode = "ghidra_only"
    elif has_asm:
        resolved_mode = "asm_only"
    else:
        raise ValueError("Must provide at least one non-empty input (`asm` or `ghidra_c`).")

    if resolved_mode in ("hybrid", "asm_only") and not has_asm:
        raise ValueError(f"Mode `{resolved_mode}` requires non-empty `asm`.")
    if resolved_mode in ("hybrid", "ghidra_only") and not has_ghidra:
        raise ValueError(f"Mode `{resolved_mode}` requires non-empty `ghidra_c`.")

    sections: list[str] = [f"Mode: {resolved_mode}"]

    if target_func_name:
        sections.append(
            f"Required entry-point function name: `{target_func_name.strip()}` "
            "(preserve this exact symbol name and compatible signature)."
        )

    if external_defs and external_defs.strip():
        sections.append(
            "### Known Declarations & Types (already included in compilation harness)\n"
            f"```c\n{external_defs.strip()}\n```"
        )

    if resolved_mode in ("hybrid", "ghidra_only") and ghidra_c:
        sections.append(f"### Ghidra Pseudo-C\n```c\n{ghidra_c.strip()}\n```")

    if resolved_mode in ("hybrid", "asm_only") and asm:
        sections.append(f"### Normalized x86-64 Assembly\n```asm\n{asm.strip()}\n```")

    sections.append(
        "Reconstruct the clean, compilable C implementation of this function."
    )
    return "\n\n".join(sections)


def build_messages(
    asm: str | None = None,
    ghidra_c: str | None = None,
    mode: InputMode | None = None,
    external_defs: str | None = None,
    target_func_name: str | None = None,
    enable_thinking: bool = True,
) -> list[dict[str, str]]:
    """Build chat messages ready for `tokenizer.apply_chat_template(...)`."""
    return [
        {"role": "system", "content": build_system_prompt(enable_thinking=enable_thinking)},
        {
            "role": "user",
            "content": build_user_prompt(
                asm=asm,
                ghidra_c=ghidra_c,
                mode=mode,
                external_defs=external_defs,
                target_func_name=target_func_name,
            ),
        },
    ]


def build_sft_messages(
    clean_c: str,
    asm: str | None = None,
    ghidra_c: str | None = None,
    mode: InputMode | None = None,
    external_defs: str | None = None,
    target_func_name: str | None = None,
    think_trace: str | None = None,
) -> list[dict[str, str]]:
    """Build full system/user/assistant messages for Stage 1a or Stage 1b SFT.

    - If `think_trace` is None: formats for Qwen3 direct mode (`enable_thinking=False`).
    - If `think_trace` is provided: formats with `<think>...</think>` for cold-start RFT.
    """
    enable_thinking = think_trace is not None
    messages = build_messages(
        asm=asm,
        ghidra_c=ghidra_c,
        mode=mode,
        external_defs=external_defs,
        target_func_name=target_func_name,
        enable_thinking=enable_thinking,
    )
    code_block = f"```c\n{clean_c.strip()}\n```"
    if think_trace is not None:
        assistant_content = f"<think>\n{think_trace.strip()}\n</think>\n\n{code_block}"
    else:
        assistant_content = code_block
    messages.append({"role": "assistant", "content": assistant_content})
    return messages


def parse_model_output(
    text: str,
    prompt_ends_with_think: bool = False,
) -> ParsedResponse:
    """Extract `<think>` trace and final fenced C code from a model completion.

    Handles both:
    1. Full assistant messages containing `<think>...</think>` followed by ```c ... ```.
    2. TRL/vLLM completions where the prompt already ended with `<think>\\n` so the
       completion begins inside the think block and emits `</think>` before the C block.
    """
    raw = text or ""
    think_text: str | None = None
    has_closed_think = False
    after_think = raw

    full_match = _FULL_THINK_RE.search(raw)
    if full_match:
        think_text = full_match.group(1).strip()
        has_closed_think = True
        after_think = raw[full_match.end() :]
    elif "</think>" in raw and (prompt_ends_with_think or "<think>" not in raw):
        before_close, rest = raw.split("</think>", 1)
        think_text = before_close.strip()
        has_closed_think = True
        after_think = rest
    elif "<think>" in raw or prompt_ends_with_think:
        # Unclosed think block (typically truncated at max_completion_length)
        think_text = raw.split("<think>", 1)[-1].strip()
        has_closed_think = False
        after_think = ""

    matches = list(_FENCED_CODE_RE.finditer(after_think))
    num_blocks = len(matches)
    if num_blocks == 0:
        return ParsedResponse(
            think_text=think_text,
            has_closed_think=has_closed_think,
            c_code=None,
            num_code_blocks=0,
            trailing_text_len=len(after_think.strip()),
        )

    last_match = matches[-1]
    c_code = last_match.group(1).strip()
    trailing = after_think[last_match.end() :].strip()
    return ParsedResponse(
        think_text=think_text,
        has_closed_think=has_closed_think,
        c_code=c_code if c_code else None,
        num_code_blocks=num_blocks,
        trailing_text_len=len(trailing),
    )
