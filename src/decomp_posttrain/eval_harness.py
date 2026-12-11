"""Frozen held-out evaluation harness, anti-leakage fingerprinting, and reporting.

Supports:
- `LLM4Binary/decompile-eval` (`humaneval`, `mbpp`, `github2025`) — includes BOTH
  assembly (`asm`) and pre-extracted Ghidra pseudo-C (`ghidra_pseudo`), enabling
  clean `asm_only` vs `ghidra_only` vs `hybrid` ablations out of the box.
- `jordiae/exebench` (`test_real`) — real-world C functions with dependencies.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from decomp_posttrain.normalizer import NormalizeConfig, normalize_x86_asm
from decomp_posttrain.prompts import InputMode, build_messages
from decomp_posttrain.rewards import RewardWeights, score_completions_batch
from decomp_posttrain.verifier import VerifyConfig

_C_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_C_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_WHITESPACE_RE = re.compile(r"\s+")
_C_FUNC_NAME_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


@dataclass(frozen=True)
class EvalItem:
    """Normalized benchmark item used across all evaluation modes."""

    item_id: str
    benchmark: str
    opt_level: str
    language: str
    func_name: str
    external_defs: str | None
    asm: str | None
    ghidra_c: str | None
    test_harness: str | None
    reference_c: str

    def supports_mode(self, mode: InputMode) -> bool:
        has_asm = bool(self.asm and self.asm.strip())
        has_ghidra = bool(self.ghidra_c and self.ghidra_c.strip())
        if mode == "hybrid":
            return has_asm and has_ghidra
        if mode == "asm_only":
            return has_asm
        if mode == "ghidra_only":
            return has_ghidra
        return False

    def to_messages(
        self,
        mode: InputMode,
        enable_thinking: bool = True,
    ) -> list[dict[str, str]]:
        """Build chat messages for this eval item in the requested mode."""
        return build_messages(
            asm=self.asm,
            ghidra_c=self.ghidra_c,
            mode=mode,
            external_defs=self.external_defs,
            target_func_name=self.func_name or None,
            enable_thinking=enable_thinking,
        )


def canonical_code_fingerprint(code: str) -> str:
    """Compute a comment- and whitespace-invariant SHA-256 fingerprint of C/C++ code."""
    no_block = _C_BLOCK_COMMENT_RE.sub("", code or "")
    no_line = _C_LINE_COMMENT_RE.sub("", no_block)
    compact = _WHITESPACE_RE.sub("", no_line)
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def export_eval_fingerprints(
    items: Sequence[EvalItem],
    output_path: str | Path,
) -> set[str]:
    """Save held-out code fingerprints to JSON for Phase 3 training deduplication."""
    hashes = sorted({canonical_code_fingerprint(it.reference_c) for it in items if it.reference_c})
    payload = {
        "num_items": len(items),
        "num_unique_hashes": len(hashes),
        "benchmarks": sorted({it.benchmark for it in items}),
        "sha256_hashes": hashes,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return set(hashes)


def load_eval_fingerprints(path: str | Path) -> set[str]:
    """Load previously exported held-out SHA-256 code fingerprints."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return set(data.get("sha256_hashes", []))


def is_contaminated(candidate_source: str, eval_hashes: set[str]) -> bool:
    """Return True if a training source function matches any held-out eval hash."""
    if not candidate_source or not eval_hashes:
        return False
    return canonical_code_fingerprint(candidate_source) in eval_hashes


def from_decompile_eval_row(
    row: Mapping[str, Any],
    split: str,
    normalize_asm: bool = True,
    norm_config: NormalizeConfig | None = None,
) -> EvalItem:
    """Convert one row from `LLM4Binary/decompile-eval` into an `EvalItem`."""
    idx = row.get("index", "0")
    opt = str(row.get("opt") or "unknown")
    lang = str(row.get("language") or "c").lower()
    func_name = str(row.get("func_name") or "").strip()
    raw_asm = str(row.get("asm") or row.get("ghidra_asm") or "").strip()
    norm_asm = (
        normalize_x86_asm(raw_asm, config=norm_config)
        if (normalize_asm and raw_asm)
        else (raw_asm or None)
    )
    ghidra_pseudo = str(row.get("ghidra_pseudo") or "").strip() or None
    func_dep = str(row.get("func_dep") or "").strip() or None
    test_code = str(row.get("test") or "").strip() or None
    ref_c = str(row.get("func") or "").strip()

    return EvalItem(
        item_id=f"decompile-eval/{split}/{idx}/{opt}",
        benchmark=split,
        opt_level=opt,
        language=lang,
        func_name=func_name,
        external_defs=func_dep,
        asm=norm_asm,
        ghidra_c=ghidra_pseudo,
        test_harness=test_code,
        reference_c=ref_c,
    )


def _infer_c_func_name(func_def: str) -> str:
    """Best-effort extraction of a function identifier from a C definition header."""
    first_brace = func_def.find("{")
    header = func_def[:first_brace] if first_brace != -1 else func_def
    matches = _C_FUNC_NAME_RE.findall(header)
    return matches[-1] if matches else ""


def from_exebench_row(
    row: Mapping[str, Any],
    index: int,
    split: str = "test_real",
    asm: str | None = None,
    ghidra_c: str | None = None,
    test_harness: str | None = None,
    opt_level: str = "O2",
    normalize_asm: bool = True,
    norm_config: NormalizeConfig | None = None,
) -> EvalItem:
    """Convert one row from `jordiae/exebench` (plus compiled artifacts) into an `EvalItem`."""
    ref_c = str(row.get("func_def") or "").strip()
    func_name = str(row.get("fname") or "").strip() or _infer_c_func_name(ref_c)
    deps = str(row.get("real_deps") or row.get("synth_deps") or "").strip() or None
    norm_asm = (
        normalize_x86_asm(asm, config=norm_config)
        if (normalize_asm and asm and asm.strip())
        else (asm.strip() if asm else None)
    )
    clean_ghidra = ghidra_c.strip() if (ghidra_c and ghidra_c.strip()) else None

    return EvalItem(
        item_id=f"exebench/{split}/{index}/{opt_level}",
        benchmark=f"exebench_{split}",
        opt_level=opt_level,
        language="c",
        func_name=func_name,
        external_defs=deps,
        asm=norm_asm,
        ghidra_c=clean_ghidra,
        test_harness=test_harness,
        reference_c=ref_c,
    )


def load_decompile_eval_items(
    splits: Sequence[str] = ("humaneval", "mbpp", "github"),
    languages: Sequence[str] = ("c",),
    opt_levels: Sequence[str] | None = None,
    max_per_split: int | None = None,
    normalize_asm: bool = True,
    repo_id: str = "LLM4Binary/decompile-eval",
) -> list[EvalItem]:
    """Load frozen `LLM4Binary/decompile-eval` items from Hugging Face."""
    from datasets import load_dataset  # Lazy import so local unit tests need no HF deps

    allowed_langs = {lang.lower() for lang in languages}
    allowed_opts = {o.upper() for o in opt_levels} if opt_levels else None
    items: list[EvalItem] = []

    for split in splits:
        # LLM4Binary/decompile-eval stores each split as `<split>/*.arrow`
        # (from DatasetDict.save_to_disk) without YAML split metadata, so map
        # each split explicitly via `data_files`.
        try:
            ds = load_dataset(repo_id, data_files={split: f"{split}/*.arrow"}, split=split)
        except Exception:
            ds = load_dataset(repo_id, split=split)
        added = 0
        for row in ds:
            item = from_decompile_eval_row(row, split=split, normalize_asm=normalize_asm)
            if allowed_langs and item.language not in allowed_langs:
                continue
            if allowed_opts and item.opt_level.upper() not in allowed_opts:
                continue
            items.append(item)
            added += 1
            if max_per_split is not None and added >= max_per_split:
                break
    return items


@dataclass(frozen=True)
class BucketMetrics:
    """Aggregated evaluation metrics for one (benchmark, opt_level) slice."""

    n_total: int
    n_with_tests: int
    format_valid_pct: float
    compilable_pct: float
    executable_pct: float | None
    avg_test_pass_rate_pct: float | None
    avg_readability: float
    avg_reward: float
    inline_asm_cheats: int


def _aggregate_bucket(records: Sequence[Mapping[str, Any]]) -> BucketMetrics:
    n = len(records)
    if n == 0:
        return BucketMetrics(0, 0, 0.0, 0.0, None, None, 0.0, 0.0, 0)

    fmt_ok = sum(1 for r in records if r["format_valid"])
    comp_ok = sum(1 for r in records if r["compiled"])
    tested = [r for r in records if r["has_tests"]]
    n_tested = len(tested)
    exec_ok = sum(1 for r in tested if r["passed_all_tests"])
    avg_pass_rate = (
        round(100.0 * sum(r["test_pass_rate"] for r in tested) / n_tested, 2)
        if n_tested > 0
        else None
    )
    compiled_recs = [r for r in records if r["compiled"]]
    avg_read = (
        round(sum(r["readability_raw"] for r in compiled_recs) / len(compiled_recs), 4)
        if compiled_recs
        else 0.0
    )
    avg_rew = round(sum(r["total_reward"] for r in records) / n, 4)
    cheats = sum(1 for r in records if r["rejected_inline_asm"])

    return BucketMetrics(
        n_total=n,
        n_with_tests=n_tested,
        format_valid_pct=round(100.0 * fmt_ok / n, 2),
        compilable_pct=round(100.0 * comp_ok / n, 2),
        executable_pct=round(100.0 * exec_ok / n_tested, 2) if n_tested > 0 else None,
        avg_test_pass_rate_pct=avg_pass_rate,
        avg_readability=avg_read,
        avg_reward=avg_rew,
        inline_asm_cheats=cheats,
    )


def evaluate_predictions(
    items: Sequence[EvalItem],
    completions: Sequence[str],
    checkpoint_name: str,
    mode: InputMode,
    weights: RewardWeights | None = None,
    verify_config: VerifyConfig | None = None,
    prompt_ends_with_think: bool = False,
) -> dict[str, Any]:
    """Verify and score model completions on a frozen set of `EvalItem`s."""
    if len(items) != len(completions):
        raise ValueError(
            f"Length mismatch: {len(items)} eval items vs {len(completions)} completions."
        )

    w = weights or RewardWeights()
    breakdowns = score_completions_batch(
        completions=completions,
        external_defs=[it.external_defs for it in items],
        test_harness=[it.test_harness for it in items],
        weights=w,
        verify_config=verify_config,
        prompt_ends_with_think=prompt_ends_with_think,
    )

    per_item: list[dict[str, Any]] = []
    by_benchmark: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_benchmark_opt: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for it, br in zip(items, breakdowns):
        rec = {
            "item_id": it.item_id,
            "benchmark": it.benchmark,
            "opt_level": it.opt_level,
            "func_name": it.func_name,
            "has_tests": bool(it.test_harness),
            "format_valid": br.parsed.is_format_valid(require_think=w.require_think),
            "compiled": br.verify.compiled,
            "passed_all_tests": br.verify.passed_all_tests,
            "test_pass_rate": br.verify.test_pass_rate,
            "timed_out": br.verify.timed_out,
            "rejected_inline_asm": br.verify.rejected_inline_asm,
            "readability_raw": br.readability_raw,
            "total_reward": br.total_reward,
            "compile_error": br.verify.compile_error,
            "runtime_error": br.verify.runtime_error,
        }
        per_item.append(rec)
        by_benchmark[it.benchmark].append(rec)
        by_benchmark_opt[f"{it.benchmark}:{it.opt_level}"].append(rec)

    return {
        "checkpoint": checkpoint_name,
        "mode": mode,
        "overall": asdict(_aggregate_bucket(per_item)),
        "by_benchmark": {
            k: asdict(_aggregate_bucket(v)) for k, v in sorted(by_benchmark.items())
        },
        "by_benchmark_opt": {
            k: asdict(_aggregate_bucket(v)) for k, v in sorted(by_benchmark_opt.items())
        },
        "items": per_item,
    }


def render_markdown_table(report: Mapping[str, Any]) -> str:
    """Render an evaluation report as a GitHub-flavored Markdown scorecard table."""
    lines = [
        f"### Eval Scorecard: `{report['checkpoint']}` (`mode={report['mode']}`)",
        "",
        "| Benchmark | Opt | N | Format % | Compilable % | Executable (Pass@1) % | Readability | Avg Reward |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def _fmt_opt_pct(val: float | None) -> str:
        return f"{val:.1f}%" if val is not None else "N/A"

    for key, stats in report["by_benchmark_opt"].items():
        bench, opt = key.split(":", 1)
        lines.append(
            f"| `{bench}` | `{opt}` | {stats['n_total']} | "
            f"{stats['format_valid_pct']:.1f}% | {stats['compilable_pct']:.1f}% | "
            f"{_fmt_opt_pct(stats['executable_pct'])} | {stats['avg_readability']:.3f} | "
            f"{stats['avg_reward']:.3f} |"
        )

    ov = report["overall"]
    lines.append(
        f"| **Overall** | **all** | **{ov['n_total']}** | "
        f"**{ov['format_valid_pct']:.1f}%** | **{ov['compilable_pct']:.1f}%** | "
        f"**{_fmt_opt_pct(ov['executable_pct'])}** | **{ov['avg_readability']:.3f}** | "
        f"**{ov['avg_reward']:.3f}** |"
    )
    return "\n".join(lines) + "\n"


def save_eval_report(
    report: Mapping[str, Any],
    json_path: str | Path,
    md_path: str | Path | None = None,
) -> None:
    """Persist evaluation JSON (full per-item diagnostics) and optional Markdown table."""
    jp = Path(json_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if md_path is not None:
        mp = Path(md_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(render_markdown_table(report), encoding="utf-8")
