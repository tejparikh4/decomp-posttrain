"""Live local tests for sandboxed C verification and composite GRPO rewards."""

from __future__ import annotations

import unittest

from decomp_posttrain.rewards import (
    RewardWeights,
    make_grpo_reward_func,
    score_c_readability,
    score_completions_batch,
)
from decomp_posttrain.verifier import VerifyConfig, verify_c_candidate


SUM_HARNESS = """\
int main(void) {
    int passed = 0;
    int total = 4;
    if (sum_range(0) == 0) passed++;
    if (sum_range(1) == 1) passed++;
    if (sum_range(5) == 15) passed++;
    if (sum_range(-3) == 0) passed++;
    printf("TESTS_PASSED=%d/%d\\n", passed, total);
    return (passed == total) ? 0 : 1;
}
"""


class TestSandboxedVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = VerifyConfig(compile_timeout_sec=5.0, exec_timeout_sec=1.5)

    def test_clean_correct_c_compiles_and_passes(self) -> None:
        c_code = """\
int sum_range(int n) {
    int total = 0;
    for (int i = 1; i <= n; i++) {
        total += i;
    }
    return total;
}
"""
        res = verify_c_candidate(c_code, test_harness=SUM_HARNESS, config=self.cfg)
        self.assertTrue(res.compiled)
        self.assertTrue(res.passed_all_tests)
        self.assertEqual(res.tests_passed, 4)
        self.assertEqual(res.tests_total, 4)
        self.assertAlmostEqual(res.test_pass_rate, 1.0)

    def test_buggy_c_gets_partial_credit(self) -> None:
        # Fails on n=5 (returns 10 instead of 15 because `< n` instead of `<= n`)
        c_code = """\
int sum_range(int n) {
    int total = 0;
    for (int i = 1; i < n; i++) {
        total += i;
    }
    return total;
}
"""
        res = verify_c_candidate(c_code, test_harness=SUM_HARNESS, config=self.cfg)
        self.assertTrue(res.compiled)
        self.assertFalse(res.passed_all_tests)
        self.assertEqual(res.tests_passed, 2)  # n=0 and n=-3 pass; n=1 and n=5 fail
        self.assertEqual(res.tests_total, 4)
        self.assertAlmostEqual(res.test_pass_rate, 0.5)

    def test_syntax_error_fails_compile(self) -> None:
        res = verify_c_candidate(
            "int sum_range(int n) { return n + ; }",
            test_harness=SUM_HARNESS,
            config=self.cfg,
        )
        self.assertFalse(res.compiled)
        self.assertFalse(res.passed_all_tests)
        self.assertTrue(len(res.compile_error) > 0)

    def test_infinite_loop_killed_by_timeout(self) -> None:
        c_code = "int sum_range(int n) { while (1) {} return 0; }"
        res = verify_c_candidate(c_code, test_harness=SUM_HARNESS, config=self.cfg)
        self.assertTrue(res.compiled)
        self.assertTrue(res.timed_out)
        self.assertFalse(res.passed_all_tests)

    def test_inline_asm_cheat_blocked(self) -> None:
        c_code = 'int sum_range(int n) { __asm__ volatile ("nop"); return n; }'
        res = verify_c_candidate(c_code, test_harness=SUM_HARNESS, config=self.cfg)
        self.assertFalse(res.compiled)
        self.assertTrue(res.rejected_inline_asm)


class TestGRPORewards(unittest.TestCase):
    def test_readability_penalizes_ghidra_artifacts(self) -> None:
        clean = "int add(int a, int b) { return a + b; }"
        ugly = """\
undefined4 FUN_00401180(long param_1, int param_2) {
    int iVar1 = *(int *)(param_1 + 0x10);
    if (iVar1 == 0) goto LAB_004011a0;
    goto LAB_004011b0;
LAB_004011a0:
    return 0;
LAB_004011b0:
    return iVar1 + param_2;
}
"""
        self.assertEqual(score_c_readability(clean), 1.0)
        self.assertLess(score_c_readability(ugly), 0.35)

    def test_grpo_group_ranking_order(self) -> None:
        # Simulate a GRPO group of 4 rollouts for the same prompt
        perfect_clean = (
            "<think>Loop from 1 to n accumulating sum; negative/zero returns 0.</think>\n"
            "```c\nint sum_range(int n) {\n"
            "    int sum = 0;\n"
            "    for (int i = 1; i <= n; i++) sum += i;\n"
            "    return sum;\n"
            "}\n```"
        )
        passing_but_ugly_ghidra = (
            "<think>Keep Ghidra structure.</think>\n"
            "```c\nint sum_range(int param_1) {\n"
            "    int iVar1 = 0; int iVar2 = 1;\n"
            "    if (param_1 < 1) goto LAB_001;\n"
            "LAB_002:\n"
            "    iVar1 += iVar2; iVar2++;\n"
            "    if (iVar2 <= param_1) goto LAB_002;\n"
            "LAB_001:\n"
            "    return iVar1;\n"
            "}\n```"
        )
        partial_buggy = (
            "<think>Accumulate up to n.</think>\n"
            "```c\nint sum_range(int n) {\n"
            "    int sum = 0;\n"
            "    for (int i = 1; i < n; i++) sum += i;\n"
            "    return sum;\n"
            "}\n```"
        )
        broken_compile = (
            "<think>Try returning sum.</think>\n"
            "```c\nint sum_range(int n) { return ???; }\n```"
        )

        # Test TRL chat-style completion format as well as plain strings
        completions = [
            [{"role": "assistant", "content": perfect_clean}],
            [{"role": "assistant", "content": passing_but_ugly_ghidra}],
            [{"role": "assistant", "content": partial_buggy}],
            [{"role": "assistant", "content": broken_compile}],
        ]
        reward_fn = make_grpo_reward_func(
            weights=RewardWeights(),
            verify_config=VerifyConfig(exec_timeout_sec=2.0),
        )
        rewards = reward_fn(
            completions=completions,
            external_defs=[None] * 4,
            test_harness=[SUM_HARNESS] * 4,
        )

        # Expected strict preference order:
        # perfect_clean (1.70) > passing_but_ugly_ghidra > partial_buggy > broken_compile (0.15)
        self.assertAlmostEqual(rewards[0], 1.70, places=3)
        self.assertGreater(rewards[0], rewards[1])
        self.assertGreater(rewards[1], rewards[2])
        self.assertGreater(rewards[2], rewards[3])
        self.assertAlmostEqual(rewards[3], 0.15, places=3)

    def test_rambling_think_trace_gets_soft_penalty(self) -> None:
        long_think = "Checking register offsets. " * 200  # > 2400 chars
        completion = (
            f"<think>{long_think}</think>\n"
            "```c\nint sum_range(int n) { return n > 0 ? n * (n + 1) / 2 : 0; }\n```"
        )
        breakdowns = score_completions_batch(
            completions=[completion],
            external_defs=[None],
            test_harness=[SUM_HARNESS],
            weights=RewardWeights(max_think_chars=1000, overlong_think_penalty=0.10),
        )
        self.assertTrue(breakdowns[0].verify.passed_all_tests)
        self.assertLess(breakdowns[0].format_reward, 0.15)


if __name__ == "__main__":
    unittest.main()
