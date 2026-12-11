"""Sandboxed C compiler and unit-test verifier for evaluation and GRPO (RLVR).

Compiles LLM-generated C code against an optional type/declaration header and
test harness inside an isolated temporary directory, executing tests with hard
timeouts, process-group teardown, and POSIX resource limits.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from typing import Sequence

DEFAULT_STD_HEADERS = """\
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
"""

# Optional structured test-harness output line: "TESTS_PASSED=7/10"
_TESTS_PASSED_RE = re.compile(r"TESTS_PASSED\s*=\s*(\d+)\s*/\s*(\d+)")

# Detects inline assembly attempts (anti-reward-hacking guard during RLVR)
_INLINE_ASM_RE = re.compile(
    r"\b(?:__asm__|__asm|asm)\s*(?:volatile\s*|__volatile__\s*|goto\s*)?\(",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VerifyConfig:
    """Sandboxing and compilation settings for C verification."""

    compiler: str | None = None
    c_standard: str = "c11"
    compile_timeout_sec: float = 5.0
    exec_timeout_sec: float = 3.0
    exec_mem_limit_mb: int = 256
    max_file_size_bytes: int = 1 * 1024 * 1024
    extra_cflags: tuple[str, ...] = ("-O1", "-w")
    block_inline_asm: bool = True
    max_workers: int = 4


@dataclass(frozen=True)
class VerifyResult:
    """Structured outcome of compiling and testing a single C candidate."""

    compiled: bool
    passed_all_tests: bool
    tests_passed: int
    tests_total: int
    timed_out: bool = False
    rejected_inline_asm: bool = False
    compile_error: str = ""
    runtime_error: str = ""

    @property
    def test_pass_rate(self) -> float:
        if self.tests_total <= 0:
            return 0.0
        return self.tests_passed / self.tests_total


def detect_c_compiler(preferred: str | None = None) -> str:
    """Resolve an available C compiler (`gcc` preferred on Linux, `clang` on macOS)."""
    candidates = [preferred] if preferred else []
    if sys.platform == "darwin":
        candidates.extend(["clang", "gcc"])
    else:
        candidates.extend(["gcc", "clang"])

    for tool in candidates:
        if tool and shutil.which(tool):
            return tool
    raise RuntimeError("No C compiler found on PATH (tried gcc, clang).")


@lru_cache(maxsize=4)
def _platform_extra_compile_flags(compiler: str) -> tuple[str, ...]:
    """Return platform-specific flags (e.g. macOS SDK fallback if default SDK mismatches ld)."""
    if sys.platform != "darwin" or os.environ.get("SDKROOT"):
        return ()

    with tempfile.TemporaryDirectory(prefix="decomp_sdk_probe_") as tmpdir:
        src = Path(tmpdir) / "probe.c"
        out = Path(tmpdir) / "probe.out"
        src.write_text("int main(void) { return 0; }\n", encoding="utf-8")
        res = subprocess.run(
            [compiler, "-w", str(src), "-o", str(out)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return ()

        sdk_dir = Path("/Library/Developer/CommandLineTools/SDKs")
        if sdk_dir.is_dir():
            for sdk in sorted(sdk_dir.glob("MacOSX*.sdk"), reverse=True):
                if sdk.name == "MacOSX.sdk":
                    continue
                probe = subprocess.run(
                    [compiler, "-w", "-isysroot", str(sdk), str(src), "-o", str(out)],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if probe.returncode == 0:
                    return ("-isysroot", str(sdk))
    return ()


def has_inline_asm(c_code: str) -> bool:
    """Return True if candidate C attempts to embed inline assembly."""
    return bool(_INLINE_ASM_RE.search(c_code or ""))


def _make_sandbox_preexec(
    cpu_seconds: int,
    mem_limit_mb: int,
    max_file_bytes: int,
):
    """Build a POSIX preexec_fn applying strict CPU, file, and memory caps."""

    def _apply_limits() -> None:
        # Put child in its own process group so timeouts cleanly kill descendants.
        os.setsid()

        def _safe_limit(res: int, soft: int, hard: int) -> None:
            try:
                resource.setrlimit(res, (soft, hard))
            except (ValueError, OSError):
                pass

        _safe_limit(resource.RLIMIT_CPU, cpu_seconds, cpu_seconds)
        _safe_limit(resource.RLIMIT_FSIZE, max_file_bytes, max_file_bytes)
        _safe_limit(resource.RLIMIT_CORE, 0, 0)

        # On Linux (Colab), enforce virtual address space and fork limits.
        # macOS dyld reserves large virtual address spaces and counts NPROC user-wide.
        if sys.platform.startswith("linux"):
            mem_bytes = mem_limit_mb * 1024 * 1024
            _safe_limit(resource.RLIMIT_AS, mem_bytes, mem_bytes)
            if hasattr(resource, "RLIMIT_NPROC"):
                _safe_limit(resource.RLIMIT_NPROC, 16, 16)

    return _apply_limits


def _run_with_group_timeout(
    cmd: Sequence[str],
    timeout_sec: float,
    cwd: str,
    preexec_fn=None,
) -> tuple[int | None, str, str, bool]:
    """Run subprocess in isolated session and kill entire process group on timeout."""
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=preexec_fn if preexec_fn is not None else os.setsid,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return None, stdout, stderr, True


def assemble_source_file(
    candidate_c: str,
    external_defs: str | None = None,
    test_harness: str | None = None,
    include_std_headers: bool = True,
) -> str:
    """Combine standard headers, known declarations, candidate C, and test harness."""
    parts: list[str] = []
    if include_std_headers:
        parts.append(DEFAULT_STD_HEADERS.strip())
    if external_defs and external_defs.strip():
        parts.append(external_defs.strip())
    parts.append(candidate_c.strip())
    if test_harness and test_harness.strip():
        parts.append(test_harness.strip())
    return "\n\n".join(parts) + "\n"


def verify_c_candidate(
    candidate_c: str | None,
    external_defs: str | None = None,
    test_harness: str | None = None,
    config: VerifyConfig | None = None,
) -> VerifyResult:
    """Compile and optionally execute a candidate C function inside a sandbox."""
    cfg = config or VerifyConfig()
    if not candidate_c or not candidate_c.strip():
        return VerifyResult(
            compiled=False,
            passed_all_tests=False,
            tests_passed=0,
            tests_total=1 if test_harness else 0,
            compile_error="Empty C candidate.",
        )

    if cfg.block_inline_asm and has_inline_asm(candidate_c):
        return VerifyResult(
            compiled=False,
            passed_all_tests=False,
            tests_passed=0,
            tests_total=1 if test_harness else 0,
            rejected_inline_asm=True,
            compile_error="Inline assembly is disallowed.",
        )

    compiler = detect_c_compiler(cfg.compiler)
    full_source = assemble_source_file(
        candidate_c=candidate_c,
        external_defs=external_defs,
        test_harness=test_harness,
    )

    with tempfile.TemporaryDirectory(prefix="decomp_verify_") as tmpdir:
        src_path = Path(tmpdir) / "candidate.c"
        out_path = Path(tmpdir) / ("candidate.out" if test_harness else "candidate.o")
        src_path.write_text(full_source, encoding="utf-8")

        compile_cmd = [
            compiler,
            f"-std={cfg.c_standard}",
            *cfg.extra_cflags,
            *_platform_extra_compile_flags(compiler),
            str(src_path),
            "-o",
            str(out_path),
        ]
        if test_harness:
            compile_cmd.append("-lm")
        else:
            compile_cmd.append("-c")

        rc, _c_out, c_err, c_timeout = _run_with_group_timeout(
            compile_cmd,
            timeout_sec=cfg.compile_timeout_sec,
            cwd=tmpdir,
        )
        if c_timeout or rc != 0:
            err_msg = "Compilation timed out." if c_timeout else c_err.strip()[:600]
            return VerifyResult(
                compiled=False,
                passed_all_tests=False,
                tests_passed=0,
                tests_total=1 if test_harness else 0,
                timed_out=c_timeout,
                compile_error=err_msg,
            )

        # Compile-only check (no test harness provided)
        if not test_harness:
            return VerifyResult(
                compiled=True,
                passed_all_tests=False,
                tests_passed=0,
                tests_total=0,
            )

        cpu_cap = max(1, math.ceil(cfg.exec_timeout_sec) + 1)
        preexec = _make_sandbox_preexec(
            cpu_seconds=cpu_cap,
            mem_limit_mb=cfg.exec_mem_limit_mb,
            max_file_bytes=cfg.max_file_size_bytes,
        )
        run_rc, run_out, run_err, run_timeout = _run_with_group_timeout(
            [str(out_path)],
            timeout_sec=cfg.exec_timeout_sec,
            cwd=tmpdir,
            preexec_fn=preexec,
        )

        if run_timeout:
            return VerifyResult(
                compiled=True,
                passed_all_tests=False,
                tests_passed=0,
                tests_total=1,
                timed_out=True,
                runtime_error="Execution timed out.",
            )

        # Parse partial credit if harness reports "TESTS_PASSED=k/n"
        match = _TESTS_PASSED_RE.search(run_out)
        if match:
            passed = int(match.group(1))
            total = max(1, int(match.group(2)))
            passed = min(passed, total)
            return VerifyResult(
                compiled=True,
                passed_all_tests=(run_rc == 0 and passed == total),
                tests_passed=passed,
                tests_total=total,
                runtime_error="" if run_rc == 0 else run_err.strip()[:400],
            )

        passed_all = run_rc == 0
        return VerifyResult(
            compiled=True,
            passed_all_tests=passed_all,
            tests_passed=1 if passed_all else 0,
            tests_total=1,
            runtime_error="" if passed_all else run_err.strip()[:400],
        )


def verify_batch(
    candidates: Sequence[str | None],
    external_defs_list: Sequence[str | None],
    test_harnesses: Sequence[str | None],
    config: VerifyConfig | None = None,
) -> list[VerifyResult]:
    """Verify a batch of C candidates in parallel using a thread pool."""
    cfg = config or VerifyConfig()
    if not (len(candidates) == len(external_defs_list) == len(test_harnesses)):
        raise ValueError("Batch inputs must have equal lengths.")
    if not candidates:
        return []

    workers = max(1, min(cfg.max_workers, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(verify_c_candidate, cand, ext, harness, cfg)
            for cand, ext, harness in zip(candidates, external_defs_list, test_harnesses)
        ]
        return [f.result() for f in futures]
