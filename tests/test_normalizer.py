"""Unit tests for symbolic x86-64 assembly normalization."""

from __future__ import annotations

import unittest

from decomp_posttrain.normalizer import (
    NormalizeConfig,
    normalization_stats,
    normalize_x86_asm,
)


SAMPLE_OBJDUMP_ATT = """\
Disassembly of section .text:

0000000000001149 <find_score_by_name>:
    1149:\tf3 0f 1e fa          \tendbr64
    114d:\t48 85 f6             \ttest   %rsi,%rsi
    1150:\t74 30                \tje     1182 <find_score_by_name+0x39>
    1152:\t48 85 ff             \ttest   %rdi,%rdi
    1155:\t74 2b                \tje     1182 <find_score_by_name+0x39>
    1157:\t41 54                \tpush   %r12
    1159:\t49 89 f4             \tmov    %rsi,%r12
    115c:\t53                   \tpush   %rbx
    115d:\t48 89 fb             \tmov    %rdi,%rbx
    1160:\t48 8b 7b 08          \tmov    0x8(%rbx),%rdi
    1164:\t48 85 ff             \ttest   %rdi,%rdi
    1167:\t74 10                \tje     1179 <find_score_by_name+0x30>
    1169:\t4c 89 e6             \tmov    %r12,%rsi
    116c:\te8 df fe ff ff       \tcall   1050 <strcmp@plt>
    1171:\t85 c0                \ttest   %eax,%eax
    1173:\t74 15                \tje     118a <find_score_by_name+0x41>
    1175:\t66 2e 0f 1f 84 00 00 \tnopw   %cs:0x0(%rax,%rax,1)
    117c:\t00 00 00
    1179:\t48 8b 5b 10          \tmov    0x10(%rbx),%rbx
    117d:\t48 85 db             \ttest   %rbx,%rbx
    1180:\t75 de                \tjne    1160 <find_score_by_name+0x17>
    1182:\tb8 ff ff ff ff       \tmov    $0xffffffff,%eax
    1187:\t5b                   \tpop    %rbx
    1188:\t41 5c                \tpop    %r12
    1189:\tc3                   \tret
    118a:\t8b 43 04             \tmov    0x4(%rbx),%eax
    118d:\teb f8                \tjmp    1187 <find_score_by_name+0x3e>
"""


class TestNormalizeX86Asm(unittest.TestCase):
    def test_objdump_att_strips_hex_nops_endbr_and_anonymizes(self) -> None:
        norm = normalize_x86_asm(SAMPLE_OBJDUMP_ATT)

        # Must not leak original function name, hex bytes, endbr64, or padding nops
        self.assertNotIn("find_score_by_name", norm)
        self.assertNotIn("f3 0f 1e fa", norm)
        self.assertNotIn("endbr64", norm)
        self.assertNotIn("nopw", norm)
        self.assertNotIn("00 00 00", norm)

        # External library call preserved without @plt noise
        self.assertIn("call strcmp", norm)
        self.assertNotIn("@plt", norm)

        # Canonical labels emitted in top-to-bottom order (.L0 through .L4)
        self.assertIn(".L0:", norm)
        self.assertIn("jne .L0", norm)
        self.assertIn(".L1:", norm)
        self.assertIn(".L2:", norm)
        self.assertIn(".L3:", norm)
        self.assertIn(".L4:", norm)
        self.assertIn("jmp .L3", norm)

        # Significant character compression
        stats = normalization_stats(SAMPLE_OBJDUMP_ATT, norm)
        self.assertGreater(stats["char_reduction_pct"], 50.0)

    def test_recursive_self_call_and_tail_call(self) -> None:
        asm = """\
0000000000001200 <factorial>:
    1200:\t83 ff 01       \tcmp    $0x1,%edi
    1203:\t7e 0d          \tjle    1212 <factorial+0x12>
    1205:\t83 ef 01       \tsub    $0x1,%edi
    1208:\te8 f3 ff ff ff \tcall   1200 <factorial>
    120d:\te9 3e fe ff ff \tjmp    1050 <helper@plt>
    1212:\tb8 01 00 00 00 \tmov    $0x1,%eax
    1217:\tc3             \tret
"""
        norm = normalize_x86_asm(asm)
        self.assertIn("call func", norm)
        self.assertIn("jmp helper", norm)
        self.assertNotIn("factorial", norm)
        self.assertIn("jle .L0", norm)

    def test_rodata_string_annotation_and_anonymous_rip_data(self) -> None:
        asm = """\
0000000000001300 <greet>:
    1300:\t48 8d 3d fd 0c 00 00 \tlea 0xcfd(%rip),%rdi        # 2004 <_IO_stdin_used+0x4>
    1307:\te8 44 fd ff ff       \tcall 1050 <puts@plt>
    130c:\tf2 0f 10 05 00 0d 00 00 \tmovsd 0xd00(%rip),%xmm0  # 2014 <_IO_stdin_used+0x14>
    1314:\tf2 0f 58 05 f8 0c 00 00 \taddsd 0xcf8(%rip),%xmm0  # 2014 <_IO_stdin_used+0x14>
    131c:\tc3                      \tret
"""
        norm = normalize_x86_asm(asm, rodata_strings={0x2004: "hello\nworld"})
        self.assertIn('lea (%rip), %rdi ; str="hello\\nworld"', norm)
        self.assertIn("call puts", norm)
        # Same anonymous constant address maps to the same DAT_0 symbol
        self.assertEqual(norm.count("; DAT_0"), 2)

    def test_gcc_symbolic_labels_canonicalized(self) -> None:
        asm = """\
    test %edi, %edi
    jle .LBB0_99
    add $1, %edi
.LBB0_99:
    mov %edi, %eax
    ret
"""
        norm = normalize_x86_asm(asm)
        self.assertIn("jle .L0", norm)
        self.assertIn(".L0:", norm)
        self.assertNotIn(".LBB0_99", norm)

    def test_intel_syntax_objdump_without_tabs(self) -> None:
        asm = """\
0000000000401120 <sum_to_n>:
  401120: 31 c0                 xor eax, eax
  401122: 85 ff                 test edi, edi
  401124: 7e 0a                 jle 401130 <sum_to_n+0x10>
  401126: 01 f8                 add eax, edi
  401128: 83 ef 01              sub edi, 0x1
  40112b: 75 f9                 jne 401126 <sum_to_n+0x6>
  401130: c3                    ret
"""
        norm = normalize_x86_asm(asm, config=NormalizeConfig(include_header=True))
        lines = norm.splitlines()
        self.assertEqual(lines[0], "<func>:")
        self.assertIn("jle .L1", norm)
        self.assertIn("jne .L0", norm)
        self.assertNotIn("sum_to_n", norm)

    def test_jump_to_stripped_endbr_redirects_to_next_insn(self) -> None:
        asm = """\
0000000000001400 <loop_entry>:
    1400:\tf3 0f 1e fa    \tendbr64
    1404:\t83 ef 01       \tsub    $0x1,%edi
    1407:\t75 f7          \tjne    1400 <loop_entry>
    1409:\tc3             \tret
"""
        norm = normalize_x86_asm(asm)
        self.assertEqual(norm.splitlines()[0], ".L0:")
        self.assertIn("jne .L0", norm)


if __name__ == "__main__":
    unittest.main()
