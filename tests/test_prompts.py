"""Unit tests for multi-mode prompt builder, input dropout, and output parser."""

from __future__ import annotations

import random
import unittest

from decomp_posttrain.prompts import (
    build_messages,
    build_sft_messages,
    build_user_prompt,
    parse_model_output,
    sample_input_mode,
)


class TestInputDropout(unittest.TestCase):
    def test_single_available_input_falls_back(self) -> None:
        self.assertEqual(sample_input_mode(has_asm=True, has_ghidra=False), "asm_only")
        self.assertEqual(sample_input_mode(has_asm=False, has_ghidra=True), "ghidra_only")
        with self.assertRaises(ValueError):
            sample_input_mode(has_asm=False, has_ghidra=False)

    def test_seeded_dropout_distribution(self) -> None:
        rng = random.Random(42)
        counts = {"hybrid": 0, "ghidra_only": 0, "asm_only": 0}
        n = 5000
        for _ in range(n):
            mode = sample_input_mode(has_asm=True, has_ghidra=True, rng=rng)
            counts[mode] += 1

        self.assertAlmostEqual(counts["hybrid"] / n, 0.50, delta=0.03)
        self.assertAlmostEqual(counts["ghidra_only"] / n, 0.30, delta=0.03)
        self.assertAlmostEqual(counts["asm_only"] / n, 0.20, delta=0.03)


class TestPromptBuilding(unittest.TestCase):
    def test_hybrid_and_single_mode_sections(self) -> None:
        asm = "mov %edi, %eax\nret"
        ghidra = "int FUN_001(int param_1) { return param_1; }"

        hybrid_prompt = build_user_prompt(
            asm=asm,
            ghidra_c=ghidra,
            mode="hybrid",
            target_func_name="identity",
            external_defs="typedef int my_int;",
        )
        self.assertIn("Mode: hybrid", hybrid_prompt)
        self.assertIn("`identity`", hybrid_prompt)
        self.assertIn("typedef int my_int;", hybrid_prompt)
        self.assertIn("### Ghidra Pseudo-C", hybrid_prompt)
        self.assertIn("### Normalized x86-64 Assembly", hybrid_prompt)

        asm_only = build_user_prompt(asm=asm, ghidra_c=ghidra, mode="asm_only")
        self.assertIn("Mode: asm_only", asm_only)
        self.assertIn("### Normalized x86-64 Assembly", asm_only)
        self.assertNotIn("### Ghidra Pseudo-C", asm_only)

        ghidra_only = build_user_prompt(asm=asm, ghidra_c=ghidra, mode="ghidra_only")
        self.assertIn("Mode: ghidra_only", ghidra_only)
        self.assertIn("### Ghidra Pseudo-C", ghidra_only)
        self.assertNotIn("### Normalized x86-64 Assembly", ghidra_only)

    def test_missing_required_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_user_prompt(asm="ret", ghidra_c=None, mode="hybrid")
        with self.assertRaises(ValueError):
            build_user_prompt(asm=None, ghidra_c="int f(){}", mode="asm_only")

    def test_sft_messages_direct_and_reasoning_modes(self) -> None:
        direct = build_sft_messages(
            clean_c="int add(int a, int b) { return a + b; }",
            asm="lea (%rdi,%rsi), %eax\nret",
            mode="asm_only",
            think_trace=None,
        )
        self.assertEqual([m["role"] for m in direct], ["system", "user", "assistant"])
        self.assertNotIn("<think>", direct[2]["content"])
        self.assertTrue(direct[2]["content"].startswith("```c\n"))

        reasoning = build_sft_messages(
            clean_c="int add(int a, int b) { return a + b; }",
            asm="lea (%rdi,%rsi), %eax\nret",
            mode="asm_only",
            think_trace="edi and esi are added via lea into eax.",
        )
        self.assertIn("<think>\nedi and esi are added via lea into eax.\n</think>", reasoning[2]["content"])
        self.assertIn("Keep your reasoning concise", reasoning[0]["content"])

    def test_build_messages_infers_mode(self) -> None:
        msgs = build_messages(asm="ret", enable_thinking=False)
        self.assertEqual(len(msgs), 2)
        self.assertIn("Mode: asm_only", msgs[1]["content"])
        self.assertNotIn("Keep your reasoning concise", msgs[0]["content"])


class TestOutputParser(unittest.TestCase):
    def test_full_think_and_single_c_block(self) -> None:
        output = (
            "<think>\n"
            "rdi is int a, esi is int b. Return a + b.\n"
            "Do not extract ```c\nint fake();\n``` from inside think.\n"
            "</think>\n\n"
            "```c\nint add(int a, int b) {\n    return a + b;\n}\n```"
        )
        parsed = parse_model_output(output)
        self.assertTrue(parsed.has_closed_think)
        self.assertTrue(parsed.is_format_valid(require_think=True))
        self.assertEqual(parsed.num_code_blocks, 1)
        self.assertIn("return a + b;", parsed.c_code or "")
        self.assertNotIn("fake", parsed.c_code or "")
        self.assertEqual(parsed.trailing_text_len, 0)

    def test_prompt_prefixed_think_completion(self) -> None:
        # Mirrors Qwen3 vLLM/TRL completions where prompt ends with "<think>\n"
        completion = (
            "rdi is pointer, [rdi+4] is int value.\n"
            "</think>\n\n"
            "```c\nint get_val(const int *p) { return p[1]; }\n```"
        )
        parsed = parse_model_output(completion, prompt_ends_with_think=True)
        self.assertTrue(parsed.has_closed_think)
        self.assertIn("[rdi+4]", parsed.think_text or "")
        self.assertEqual(parsed.c_code, "int get_val(const int *p) { return p[1]; }")
        self.assertTrue(parsed.is_format_valid(require_think=True))

    def test_truncated_unclosed_think_fails_cleanly(self) -> None:
        truncated = "<think>\nStill analyzing registers and hit max tokens..."
        parsed = parse_model_output(truncated)
        self.assertFalse(parsed.has_closed_think)
        self.assertIsNone(parsed.c_code)
        self.assertFalse(parsed.is_format_valid(require_think=True))

    def test_direct_mode_without_think(self) -> None:
        direct = "```c\nint zero(void) { return 0; }\n```"
        parsed = parse_model_output(direct)
        self.assertFalse(parsed.has_closed_think)
        self.assertTrue(parsed.is_format_valid(require_think=False))
        self.assertFalse(parsed.is_format_valid(require_think=True))

    def test_multiple_code_blocks_flagged(self) -> None:
        messy = "<think>ok</think>\n```c\nint a(){}\n```\n```c\nint b(){}\n```"
        parsed = parse_model_output(messy)
        self.assertEqual(parsed.num_code_blocks, 2)
        self.assertFalse(parsed.is_format_valid(require_think=True))


if __name__ == "__main__":
    unittest.main()
