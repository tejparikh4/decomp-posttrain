"""Symbolic x86-64 assembly normalizer for neural decompilation.

Converts verbose `objdump` / GCC / Clang disassembly into compact, canonical
assembly by:
1. Stripping raw instruction hex bytes and hex-only continuation lines.
2. Stripping CET markers (`endbr64`) and compiler alignment NOPs while
   preserving branch targets that land on stripped instructions.
3. Canonicalizing internal branch targets into sequential `.L0`, `.L1`, ...
   labels (works for both address-based `objdump` jumps and `.LBB*` labels).
4. Anonymizing self-function references to prevent ground-truth name leakage,
   while preserving external library call targets (e.g. `strcmp`, `malloc`).
5. Annotating RIP-relative `.rodata` string literals (when provided) or
   canonical `DAT_0`, `DAT_1`, ... symbols for anonymous data references.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping


@dataclass(frozen=True)
class NormalizeConfig:
    """Configuration options for x86-64 assembly normalization."""

    anonymize_func_name: bool = True
    anon_name: str = "func"
    strip_endbr: bool = True
    strip_nops: bool = True
    include_header: bool = False
    canonicalize_rip_data: bool = True
    max_string_preview: int = 80


@dataclass(frozen=True)
class _ParsedInsn:
    address: int | None
    mnemonic: str
    operands: str
    comment: str | None
    existing_labels: tuple[str, ...] = ()


# Matches function headers like: "0000000000001149 <find_score>:" or "<func0>:"
_FUNC_HEADER_RE = re.compile(
    r"^\s*(?:[0-9a-fA-F]+\s+)?<([^>]+)>:\s*$"
)

# Matches standalone assembly labels like ".LBB0_2:", ".L3:", "L1:"
_STANDALONE_LABEL_RE = re.compile(
    r"^\s*(\.?L[A-Za-z0-9_.$]+):\s*(?:[#;].*)?$"
)

# Matches objdump lines: "<hex_addr>:\t<hex bytes>\t<insn>" or "<hex_addr>:\t<insn>"
_OBJDUMP_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s*(.*)$")

# Matches leading hex byte encodings emitted by objdump (e.g. "48 89 e5", "f3 0f 1e fa")
_HEX_BYTES_PREFIX_RE = re.compile(
    r"^((?:[0-9a-fA-F]{2}\s+)+)(.*)$"
)

# Pure hex-byte continuation line (no instruction follows)
_HEX_ONLY_RE = re.compile(r"^(?:[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*$")

# Section/file boilerplate lines from objdump
_NOISE_LINE_RE = re.compile(
    r"^\s*(?:Disassembly of section\b|.*\bfile format\b|\.\.\.)"
)

# Conditional and unconditional x86-64 branch mnemonics
_BRANCH_MNEMONICS = frozenset(
    {
        "jmp",
        "jmpq",
        "je",
        "jne",
        "jz",
        "jnz",
        "jg",
        "jge",
        "jl",
        "jle",
        "ja",
        "jae",
        "jb",
        "jbe",
        "js",
        "jns",
        "jo",
        "jno",
        "jp",
        "jnp",
        "jpe",
        "jpo",
        "jc",
        "jnc",
        "jcxz",
        "jecxz",
        "jrcxz",
        "loop",
        "loope",
        "loopne",
        "loopz",
        "loopnz",
    }
)

_CALL_MNEMONICS = frozenset({"call", "callq"})

# Matches branch/call target like: "1180 <find_score+0x37>" or "1050 <strcmp@plt>" or "0x1180"
_TARGET_ADDR_SYM_RE = re.compile(
    r"^(?:0x)?([0-9a-fA-F]+)(?:\s+<([^>]+)>)?$"
)

# Matches RIP-relative comment like: "2004 <_IO_stdin_used+0x4>" or "0x2004"
_RIP_COMMENT_RE = re.compile(
    r"^(?:0x)?([0-9a-fA-F]+)(?:\s+<([^>]+)>)?$"
)

# Matches RIP-relative memory operand in AT&T ("0xe8d(%rip)") or Intel ("[rip+0xe8d]")
_ATT_RIP_OPERAND_RE = re.compile(r"(?:-?0x[0-9a-fA-F]+|-?\d+)\(%rip\)")
_INTEL_RIP_OPERAND_RE = re.compile(r"\[rip\s*[+-]\s*(?:0x[0-9a-fA-F]+|\d+)\]")

# Existing symbolic jump targets in GCC/Clang assembly (e.g. ".LBB0_2", ".L12")
_SYMBOLIC_LABEL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.$])(\.?L[A-Za-z0-9_.$]+)(?![A-Za-z0-9_.$])"
)

# Noise symbols in objdump comments that don't carry semantic meaning
_NOISE_DATA_SYMBOLS = frozenset(
    {
        "_IO_stdin_used",
        ".rodata",
        ".data",
        ".bss",
        ".text",
        "__dso_handle",
    }
)


def _strip_objdump_hex_bytes(rest: str) -> str:
    """Remove leading objdump machine-code hex bytes from an instruction column."""
    if not rest or _HEX_ONLY_RE.match(rest):
        return ""

    # Standard objdump separates address, hex bytes, and instruction with tabs.
    if "\t" in rest:
        parts = rest.split("\t", 1)
        if _HEX_ONLY_RE.match(parts[0].strip()):
            return parts[1].strip()
        return rest.strip()

    # Fallback for space-expanded objdump output: peel leading two-hex-digit pairs
    # only when followed by a non-hex instruction mnemonic.
    m = _HEX_BYTES_PREFIX_RE.match(rest)
    if m:
        tail = m.group(2).strip()
        if tail and not _HEX_ONLY_RE.match(tail):
            return tail
    return rest.strip()


def _split_comment(insn_text: str) -> tuple[str, str | None]:
    """Split an assembly instruction from its trailing `#` or `;` comment."""
    for sep in ("#", ";"):
        idx = insn_text.find(sep)
        if idx != -1:
            return insn_text[:idx].strip(), insn_text[idx + 1 :].strip()
    return insn_text.strip(), None


def _is_nop_instruction(mnemonic: str, operands: str) -> bool:
    """Return True if instruction is pure alignment padding."""
    m = mnemonic.lower()
    ops = re.sub(r"\s+", "", operands.lower())
    if m in {"nop", "nopw", "nopl", "nopq"}:
        return True
    if m in {"cs", "data16", "rex.w"} and "nop" in ops:
        return True
    if m == "xchg" and ops in {"%ax,%ax", "ax,ax", "%eax,%eax", "eax,eax"}:
        return True
    return False


def _clean_symbol_name(sym: str) -> str:
    """Strip PLT / GLIBC version suffixes from external symbol names."""
    cleaned = sym.strip()
    if "@plt" in cleaned:
        cleaned = cleaned.split("@plt", 1)[0]
    if "@@" in cleaned:
        cleaned = cleaned.split("@@", 1)[0]
    elif "@" in cleaned:
        cleaned = cleaned.split("@", 1)[0]
    return cleaned


def _format_rodata_string(text: str, max_len: int) -> str:
    """Escape and truncate a `.rodata` string literal for inline annotation."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace('"', '\\"')
    )
    if len(escaped) > max_len:
        escaped = escaped[: max_len - 3] + "..."
    return f'str="{escaped}"'


def _normalize_operands_whitespace(operands: str) -> str:
    """Collapse erratic objdump padding while keeping readable comma spacing."""
    if not operands:
        return ""
    s = re.sub(r"\s+", " ", operands.strip())
    s = re.sub(r"\s*,\s*", ", ", s)
    return s


def normalize_x86_asm(
    raw_asm: str,
    rodata_strings: Mapping[int, str] | None = None,
    config: NormalizeConfig | None = None,
) -> str:
    """Normalize raw x86-64 disassembly into compact, symbolic assembly.

    Args:
        raw_asm: Raw `objdump` or GCC/Clang x86-64 disassembly of a function.
        rodata_strings: Optional mapping from virtual address (int) to string
            literal extracted from `.rodata` for inline annotation.
        config: Optional `NormalizeConfig` controlling stripping/anonymization.

    Returns:
        Normalized assembly string with sequential `.L0`, `.L1`, ... labels.
    """
    cfg = config or NormalizeConfig()
    strings = rodata_strings or {}

    func_name: str | None = None
    parsed: list[_ParsedInsn] = []
    pending_labels: list[str] = []
    min_seen_addr: int | None = None

    # --- Pass 1: Parse instructions & drop noise/padding ---
    for raw_line in raw_asm.splitlines():
        line = raw_line.rstrip()
        if not line.strip() or _NOISE_LINE_RE.match(line):
            continue

        header_match = _FUNC_HEADER_RE.match(line)
        if header_match:
            if func_name is None:
                func_name = header_match.group(1).strip()
            continue

        label_match = _STANDALONE_LABEL_RE.match(line)
        if label_match:
            pending_labels.append(label_match.group(1))
            continue

        addr: int | None = None
        obj_match = _OBJDUMP_LINE_RE.match(line)
        if obj_match:
            addr = int(obj_match.group(1), 16)
            if min_seen_addr is None or addr < min_seen_addr:
                min_seen_addr = addr
            insn_part = _strip_objdump_hex_bytes(obj_match.group(2))
            if not insn_part:
                continue
        else:
            insn_part = line.strip()

        insn_body, comment = _split_comment(insn_part)
        if not insn_body:
            continue

        tokens = insn_body.split(None, 1)
        mnemonic = tokens[0]
        operands = tokens[1] if len(tokens) > 1 else ""

        low_mnem = mnemonic.lower()
        if cfg.strip_endbr and low_mnem in {"endbr64", "endbr32"}:
            continue
        if cfg.strip_nops and _is_nop_instruction(low_mnem, operands):
            continue

        parsed.append(
            _ParsedInsn(
                address=addr,
                mnemonic=mnemonic,
                operands=operands,
                comment=comment,
                existing_labels=tuple(pending_labels),
            )
        )
        pending_labels.clear()

    addr_to_idx: dict[int, int] = {}
    existing_label_to_idx: dict[str, int] = {}
    for idx, insn in enumerate(parsed):
        if insn.address is not None:
            addr_to_idx[insn.address] = idx
        for lbl in insn.existing_labels:
            existing_label_to_idx[lbl] = idx

    # Also map any stripped instruction address (e.g. a jump landing on `endbr64`
    # or padding `nop`) to the next instruction with address >= target.
    kept_addrs = sorted(addr_to_idx.keys())
    lower_bound = min_seen_addr if min_seen_addr is not None else (kept_addrs[0] if kept_addrs else 0)

    def _resolve_addr_to_idx(target_addr: int) -> int | None:
        if target_addr in addr_to_idx:
            return addr_to_idx[target_addr]
        if not kept_addrs:
            return None
        # Only redirect if target falls inside [min_seen_addr, last_addr] of this function
        if lower_bound <= target_addr <= kept_addrs[-1]:
            for a in kept_addrs:
                if a >= target_addr:
                    return addr_to_idx[a]
        return None

    # --- Pass 2: Collect internal jump targets in instruction order ---
    referenced_indices: set[int] = set()
    for insn in parsed:
        low_mnem = insn.mnemonic.lower()
        if low_mnem in _BRANCH_MNEMONICS:
            target_match = _TARGET_ADDR_SYM_RE.match(insn.operands.strip())
            if target_match:
                target_addr = int(target_match.group(1), 16)
                target_idx = _resolve_addr_to_idx(target_addr)
                if target_idx is not None:
                    referenced_indices.add(target_idx)
            else:
                # Check symbolic GCC/Clang label reference
                sym_match = _SYMBOLIC_LABEL_TOKEN_RE.search(insn.operands)
                if sym_match and sym_match.group(1) in existing_label_to_idx:
                    referenced_indices.add(existing_label_to_idx[sym_match.group(1)])

    # Assign canonical .L0, .L1, ... labels in top-to-bottom instruction order
    idx_to_canon_label: dict[int, str] = {
        idx: f".L{i}" for i, idx in enumerate(sorted(referenced_indices))
    }

    # --- Pass 3: Rewrite operands, calls, comments, and emit clean lines ---
    output_lines: list[str] = []
    if cfg.include_header:
        display_name = cfg.anon_name if cfg.anonymize_func_name else (func_name or cfg.anon_name)
        output_lines.append(f"<{display_name}>:")

    rip_data_ids: dict[int, str] = {}

    def _get_rip_symbol(data_addr: int) -> str:
        if data_addr not in rip_data_ids:
            rip_data_ids[data_addr] = f"DAT_{len(rip_data_ids)}"
        return rip_data_ids[data_addr]

    for idx, insn in enumerate(parsed):
        if idx in idx_to_canon_label:
            output_lines.append(f"{idx_to_canon_label[idx]}:")

        low_mnem = insn.mnemonic.lower()
        operands = insn.operands.strip()
        inline_note: str | None = None

        if low_mnem in _BRANCH_MNEMONICS:
            target_match = _TARGET_ADDR_SYM_RE.match(operands)
            if target_match:
                target_addr = int(target_match.group(1), 16)
                target_sym = target_match.group(2)
                target_idx = _resolve_addr_to_idx(target_addr)
                if target_idx is not None and target_idx in idx_to_canon_label:
                    operands = idx_to_canon_label[target_idx]
                elif target_sym:
                    # External tail-call (e.g. `jmp 1050 <free@plt>`)
                    cleaned = _clean_symbol_name(target_sym)
                    if cfg.anonymize_func_name and func_name and cleaned == func_name:
                        cleaned = cfg.anon_name
                    operands = cleaned
            else:
                # Replace GCC/Clang label with canonical .L#
                def _sub_label(m: re.Match[str]) -> str:
                    lbl = m.group(1)
                    if lbl in existing_label_to_idx:
                        t_idx = existing_label_to_idx[lbl]
                        if t_idx in idx_to_canon_label:
                            return idx_to_canon_label[t_idx]
                    return lbl

                operands = _SYMBOLIC_LABEL_TOKEN_RE.sub(_sub_label, operands)

        elif low_mnem in _CALL_MNEMONICS:
            target_match = _TARGET_ADDR_SYM_RE.match(operands)
            if target_match and target_match.group(2):
                cleaned = _clean_symbol_name(target_match.group(2))
                if cfg.anonymize_func_name and func_name and cleaned == func_name:
                    cleaned = cfg.anon_name
                operands = cleaned
            elif cfg.anonymize_func_name and func_name and operands == func_name:
                operands = cfg.anon_name

        # Handle RIP-relative data/string references
        if insn.comment and ("%rip" in operands or "rip" in operands.lower()):
            rip_match = _RIP_COMMENT_RE.match(insn.comment)
            if rip_match:
                data_addr = int(rip_match.group(1), 16)
                data_sym = rip_match.group(2)
                if data_addr in strings:
                    inline_note = _format_rodata_string(
                        strings[data_addr], cfg.max_string_preview
                    )
                    if cfg.canonicalize_rip_data:
                        operands = _ATT_RIP_OPERAND_RE.sub("(%rip)", operands)
                        operands = _INTEL_RIP_OPERAND_RE.sub("[rip]", operands)
                elif cfg.canonicalize_rip_data:
                    base_sym = (
                        _clean_symbol_name(data_sym.split("+", 1)[0])
                        if data_sym
                        else ""
                    )
                    if data_sym and "+" not in data_sym and base_sym not in _NOISE_DATA_SYMBOLS:
                        inline_note = base_sym
                    else:
                        inline_note = _get_rip_symbol(data_addr)
                    operands = _ATT_RIP_OPERAND_RE.sub("(%rip)", operands)
                    operands = _INTEL_RIP_OPERAND_RE.sub("[rip]", operands)

        operands = _normalize_operands_whitespace(operands)
        line_out = f"{insn.mnemonic} {operands}".rstrip()
        if inline_note:
            line_out = f"{line_out} ; {inline_note}"
        output_lines.append(line_out)

    return "\n".join(output_lines)


def normalization_stats(raw_asm: str, normalized_asm: str) -> dict[str, float | int]:
    """Compute basic size and compression metrics for logging & ablations."""
    raw_chars = len(raw_asm)
    norm_chars = len(normalized_asm)
    raw_lines = len([ln for ln in raw_asm.splitlines() if ln.strip()])
    norm_lines = len([ln for ln in normalized_asm.splitlines() if ln.strip()])
    char_reduction = (1.0 - (norm_chars / raw_chars)) if raw_chars > 0 else 0.0
    return {
        "raw_chars": raw_chars,
        "norm_chars": norm_chars,
        "raw_lines": raw_lines,
        "norm_lines": norm_lines,
        "char_reduction_pct": round(char_reduction * 100.0, 2),
    }
