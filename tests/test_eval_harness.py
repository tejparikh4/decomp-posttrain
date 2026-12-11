"""Unit tests for the frozen eval harness, anti-leakage hashing, and reporting."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from decomp_posttrain.eval_harness import (
    canonical_code_fingerprint,
    evaluate_predictions,
    export_eval_fingerprints,
    from_decompile_eval_row,
    from_exebench_row,
    is_contaminated,
    load_eval_fingerprints,
    render_markdown_table,
    save_eval_report,
)
from decomp_posttrain.verifier import VerifyConfig


class TestEvalHarness(unittest.TestCase):
    def test_decompile_eval_row_adapter_and_modes(self) -> None:
        row = {
            "index": 7,
            "func_name": "add_two",
            "func_dep": "",
            "func": "int add_two(int a, int b) { return a + b; }",
            "test": "int main(void) { return (add_two(2, 3) == 5) ? 0 : 1; }",
            "opt": "O2",
            "language": "c",
            "asm": "0000000000001120 <add_two>:\n 1120:\t8d 04 37 \tlea (%rdi,%rsi,1),%eax\n 1123:\tc3 \tret\n",
            "ghidra_pseudo": "int FUN_001(int param_1, int param_2) { return param_1 + param_2; }",
        }
        item = from_decompile_eval_row(row, split="humaneval")
        self.assertEqual(item.item_id, "decompile-eval/humaneval/7/O2")
        self.assertTrue(item.supports_mode("hybrid"))
        self.assertTrue(item.supports_mode("asm_only"))
        self.assertTrue(item.supports_mode("ghidra_only"))
        self.assertNotIn("add_two", item.asm or "")
        msgs = item.to_messages(mode="hybrid", enable_thinking=True)
        self.assertIn("`add_two`", msgs[1]["content"])
        self.assertIn("### Ghidra Pseudo-C", msgs[1]["content"])
        self.assertIn("### Normalized x86-64 Assembly", msgs[1]["content"])

    def test_exebench_row_infers_func_name(self) -> None:
        row = {
            "func_def": "static int helper_mul(int x, int y) {\n  return x * y;\n}",
            "real_deps": "typedef int i32;",
        }
        item = from_exebench_row(row, index=3, asm="imul %esi, %edi\nmov %edi, %eax\nret")
        self.assertEqual(item.func_name, "helper_mul")
        self.assertEqual(item.external_defs, "typedef int i32;")
        self.assertTrue(item.supports_mode("asm_only"))
        self.assertFalse(item.supports_mode("hybrid"))

    def test_anti_leakage_fingerprint_ignores_comments_and_whitespace(self) -> None:
        ref = "int f(int x) {\n    // compute square\n    return x * x;\n}\n"
        reformatted = "int f(int x){/* different comment */return x*x;}"
        different = "int f(int x){return x+x;}"

        self.assertEqual(
            canonical_code_fingerprint(ref),
            canonical_code_fingerprint(reformatted),
        )
        self.assertNotEqual(
            canonical_code_fingerprint(ref),
            canonical_code_fingerprint(different),
        )

        item = from_decompile_eval_row(
            {"index": 1, "func_name": "f", "func": ref, "opt": "O0", "language": "c", "asm": "ret"},
            split="github2025",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            fp_path = Path(tmpdir) / "eval_fingerprints.json"
            export_eval_fingerprints([item], fp_path)
            loaded = load_eval_fingerprints(fp_path)
            self.assertTrue(is_contaminated(reformatted, loaded))
            self.assertFalse(is_contaminated(different, loaded))

    def test_end_to_end_evaluate_predictions_and_report(self) -> None:
        item_tested = from_decompile_eval_row(
            {
                "index": 0,
                "func_name": "square",
                "func": "int square(int x) { return x * x; }",
                "test": "int main(void) { return (square(4) == 16 && square(-3) == 9) ? 0 : 1; }",
                "opt": "O2",
                "language": "c",
                "asm": "imul %edi, %edi\nmov %edi, %eax\nret",
                "ghidra_pseudo": "int FUN_1(int p) { return p * p; }",
            },
            split="humaneval",
        )
        item_compile_only = from_decompile_eval_row(
            {
                "index": 1,
                "func_name": "negate",
                "func": "int negate(int x) { return -x; }",
                "test": "",  # Matches github2025 compile-only split
                "opt": "O3",
                "language": "c",
                "asm": "mov %edi, %eax\nneg %eax\nret",
                "ghidra_pseudo": "int FUN_2(int p) { return -p; }",
            },
            split="github2025",
        )

        completions = [
            "<think>Square input x.</think>\n```c\nint square(int x) { return x * x; }\n```",
            "<think>Negate input.</think>\n```c\nint negate(int x) { return -x; }\n```",
        ]
        report = evaluate_predictions(
            items=[item_tested, item_compile_only],
            completions=completions,
            checkpoint_name="Qwen/Qwen3-8B (base)",
            mode="hybrid",
            verify_config=VerifyConfig(exec_timeout_sec=2.0),
        )

        self.assertEqual(report["overall"]["n_total"], 2)
        self.assertEqual(report["overall"]["n_with_tests"], 1)
        self.assertEqual(report["overall"]["compilable_pct"], 100.0)
        self.assertEqual(report["overall"]["executable_pct"], 100.0)
        self.assertIsNone(report["by_benchmark"]["github2025"]["executable_pct"])

        md = render_markdown_table(report)
        self.assertIn("| `humaneval` | `O2` |", md)
        self.assertIn("| `github2025` | `O3` |", md)
        self.assertIn("N/A", md)

        with tempfile.TemporaryDirectory() as tmpdir:
            jp = Path(tmpdir) / "report.json"
            mp = Path(tmpdir) / "report.md"
            save_eval_report(report, jp, mp)
            self.assertTrue(jp.is_file())
            self.assertTrue(mp.is_file())


if __name__ == "__main__":
    unittest.main()
