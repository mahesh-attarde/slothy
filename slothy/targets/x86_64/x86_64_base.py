#
# Copyright (c) 2025
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

# Author : Mahesh Attarde <mahesh.iiith@gmail.com>
# This is experiemental work to play around with optimizations, not prod quality.
"""
Partial SLOTHY architecture model for x86-64
TODO: In first iteration, I added simple day 0 test. Most functionality is not tested.
It serves as boilerplate from other architecture.
"""

import logging
import re
import math
import sys
from enum import Enum
from functools import cache
from sympy import simplify

from unicorn import (
    UC_ARCH_X86,
    UC_MODE_64,
)

# TODO:
# X86 Has sub-registers, those are not modelled here.
# SIMD registers like ymm and zmm are not modelled.
# We are dependent on what is modelled by unicorn.
from unicorn.x86_const import (
    UC_X86_REG_RAX, UC_X86_REG_RBX, UC_X86_REG_RCX, UC_X86_REG_RDX,
    UC_X86_REG_RSI, UC_X86_REG_RDI, UC_X86_REG_RBP, UC_X86_REG_RSP,
    UC_X86_REG_R8, UC_X86_REG_R9, UC_X86_REG_R10, UC_X86_REG_R11,
    UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15,
    UC_X86_REG_RIP,
    UC_X86_REG_XMM0, UC_X86_REG_XMM1, UC_X86_REG_XMM2, UC_X86_REG_XMM3,
    UC_X86_REG_XMM4, UC_X86_REG_XMM5, UC_X86_REG_XMM6, UC_X86_REG_XMM7,
    UC_X86_REG_XMM8, UC_X86_REG_XMM9, UC_X86_REG_XMM10, UC_X86_REG_XMM11,
    UC_X86_REG_XMM12, UC_X86_REG_XMM13, UC_X86_REG_XMM14, UC_X86_REG_XMM15,
    UC_X86_REG_XMM16, UC_X86_REG_XMM17, UC_X86_REG_XMM18, UC_X86_REG_XMM19,
    UC_X86_REG_XMM20, UC_X86_REG_XMM21, UC_X86_REG_XMM22, UC_X86_REG_XMM23,
    UC_X86_REG_XMM24, UC_X86_REG_XMM25, UC_X86_REG_XMM26, UC_X86_REG_XMM27,
    UC_X86_REG_XMM28, UC_X86_REG_XMM29, UC_X86_REG_XMM30, UC_X86_REG_XMM31,
)

from slothy.targets.common import FatalParsingException, UnknownInstruction
from slothy.helper import Loop, SourceLine

arch_name = "x86_64"

llvm_mca_arch = "x86-64"
llvm_mc_arch = "x86-64"

# TODO: llvm mc attr for is hardcoded here. It should be set based on extensions. 
# this is global so did not fix rightway.
llvm_mc_attr = "avx512f"  # Default to AVX-512 support

unicorn_arch = UC_ARCH_X86
unicorn_mode = UC_MODE_64


class X86Extension(Enum):
    """x86 ISA feature sets that can be composed into an architecture."""

    BASE = "base"
    AVX = "avx"
    AVX2 = "avx2"
    AVX512 = "avx512"

    @classmethod
    def parse_many(cls, exts):
        if exts is None:
            return {cls.BASE, cls.AVX, cls.AVX2, cls.AVX512}
        if isinstance(exts, (str, Enum)):
            exts = [exts]

        enabled = set()
        for e in exts:
            if isinstance(e, cls):
                enabled.add(e)
                continue
            if isinstance(e, Enum):
                e = str(e)
            e = str(e).strip().lower()
            if e in {"base", "x86", "x86_64"}:
                enabled.add(cls.BASE)
            elif e in {"avx"}:
                enabled.add(cls.AVX)
            elif e in {"avx2"}:
                enabled.add(cls.AVX2)
            elif e in {"avx512", "avx-512", "avx512f"}:
                enabled.add(cls.AVX512)
            else:
                raise ValueError(f"Unknown x86 extension '{e}'")

        # Implied dependencies.
        if cls.AVX512 in enabled:
            enabled.add(cls.AVX)
            enabled.add(cls.AVX2)
            enabled.add(cls.BASE)
        if cls.AVX2 in enabled:
            enabled.add(cls.AVX)
            enabled.add(cls.BASE)
        if cls.AVX in enabled:
            enabled.add(cls.BASE)

        return enabled


class RegisterType(Enum):
    """Register types in x86-64 architecture"""
    GPR = 1          # General purpose registers (rax, rbx, etc.)
    SIMD = 2         # SIMD registers (xmm, ymm, zmm)
    STACK_SIMD = 3   # Stack locations for SIMD registers
    STACK_GPR = 4    # Stack locations for GPR
    FLAGS = 5        # RFLAGS register
    HINT = 6         # Hint registers (for dependency tracking)

    def __str__(self):
        return self.name

    def __repr__(self):
        return self.name

    @cache
    def _spillable(reg_type):
        return reg_type in [RegisterType.GPR]
    
    spillable = staticmethod(_spillable)

    @staticmethod
    def callee_saved_registers():
        """Return callee-saved registers per System V AMD64 ABI"""
        return [f"r{i}" for i in ["bx", "bp", "12", "13", "14", "15"]]

    @staticmethod
    def unicorn_link_register():
        """x86-64 doesn't have a dedicated link register"""
        return None

    @staticmethod
    def unicorn_stack_pointer():
        return UC_X86_REG_RSP

    @staticmethod
    def unicorn_program_counter():
        return UC_X86_REG_RIP

    @cache
    def _unicorn_reg_by_name(reg):
        """Converts string name of register into numerical identifiers used
        within the unicorn engine"""
        
        gpr_map = {
            "rax": UC_X86_REG_RAX, "rbx": UC_X86_REG_RBX,
            "rcx": UC_X86_REG_RCX, "rdx": UC_X86_REG_RDX,
            "rsi": UC_X86_REG_RSI, "rdi": UC_X86_REG_RDI,
            "rbp": UC_X86_REG_RBP, "rsp": UC_X86_REG_RSP,
            "r8": UC_X86_REG_R8, "r9": UC_X86_REG_R9,
            "r10": UC_X86_REG_R10, "r11": UC_X86_REG_R11,
            "r12": UC_X86_REG_R12, "r13": UC_X86_REG_R13,
            "r14": UC_X86_REG_R14, "r15": UC_X86_REG_R15,
        }
        
        xmm_map = {
            f"xmm{i}": getattr(__import__('unicorn.x86_const'), f'UC_X86_REG_XMM{i}')
            for i in range(32)
        }
        
        return {**gpr_map, **xmm_map}.get(reg.lower(), None)

    unicorn_reg_by_name = staticmethod(_unicorn_reg_by_name)

    @cache
    def _list_registers(
        reg_type, only_extra=False, only_normal=False, with_variants=False
    ):
        """Return the list of all registers of a given type"""
        
        stack_simd = [f"XMMSTACK{i}" for i in range(8)]
        stack_gpr = [f"STACK{i}" for i in range(8)]
        
        # General purpose registers (64-bit)
        gprs_normal = ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp"] + \
                     [f"r{i}" for i in range(8, 16)]
        
        # SIMD registers - supporting XMM (128-bit), YMM (256-bit), ZMM (512-bit)
        # For now, we use xmm as the canonical name
        simd_normal = [f"xmm{i}" for i in range(32)]
        
        gprs_extra = []
        simd_extra = []
        
        # Variants: 32-bit (eax), 16-bit (ax), 8-bit (al, ah)
        gprs_variants = (
            ["eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp"] +
            [f"r{i}d" for i in range(8, 16)] +
            ["ax", "bx", "cx", "dx", "si", "di", "bp", "sp"] +
            [f"r{i}w" for i in range(8, 16)]
        )
        
        # YMM and ZMM variants
        simd_variants = [f"ymm{i}" for i in range(32)] + [f"zmm{i}" for i in range(32)]
        
        hints = (
            [f"t{i}" for i in range(100)] +
            [f"t{i}{j}" for i in range(8) for j in range(8)] +
            [f"t{i}_{j}" for i in range(16) for j in range(16)]
        )
        
        flags = ["flags"]
        
        gprs = []
        simd = []
        if not only_extra:
            gprs += gprs_normal
            simd += simd_normal
        if not only_normal:
            gprs += gprs_extra
            simd += simd_extra
        if with_variants:
            gprs += gprs_variants
            simd += simd_variants
        
        return {
            RegisterType.GPR: gprs,
            RegisterType.STACK_GPR: stack_gpr,
            RegisterType.STACK_SIMD: stack_simd,
            RegisterType.SIMD: simd,
            RegisterType.HINT: hints,
            RegisterType.FLAGS: flags,
        }[reg_type]

    list_registers = staticmethod(_list_registers)

    @staticmethod
    def find_type(r):
        """Find type of architectural register"""
        
        if r.startswith("hint_"):
            return RegisterType.HINT
        
        for ty in RegisterType:
            if r in RegisterType.list_registers(ty):
                return ty
        
        return None

    @staticmethod
    def is_renamed(ty):
        """Indicate if register type should be subject to renaming"""
        if ty == RegisterType.HINT:
            return False
        return True

    @staticmethod
    def from_string(string):
        """Find register type from string"""
        string = string.lower()
        return {
            "xmmstack": RegisterType.STACK_SIMD,
            "stack": RegisterType.STACK_GPR,
            "simd": RegisterType.SIMD,
            "gpr": RegisterType.GPR,
            "hint": RegisterType.HINT,
            "flags": RegisterType.FLAGS,
        }.get(string, None)

    @staticmethod
    def default_reserved():
        """Return the list of registers that should be reserved by default"""
        return set(["flags", "rsp"] + RegisterType.list_registers(RegisterType.HINT))

    @staticmethod
    def default_aliases():
        """Register aliases used by the architecture"""
        return {}

# TODO: Not Tested
class Branch:
    """Helper for emitting branches"""

    @staticmethod
    def if_equal(cnt, val, lbl):
        """Emit assembly for a branch-if-equal sequence"""
        yield f"cmp {cnt}, {val}"
        yield f"je {lbl}"

    @staticmethod
    def if_greater_equal(cnt, val, lbl):
        """Emit assembly for a branch-if-greater-equal sequence"""
        yield f"cmp {cnt}, {val}"
        yield f"jge {lbl}"

    @staticmethod
    def unconditional(lbl):
        """Emit unconditional branch"""
        yield f"jmp {lbl}"

# TODO: Not Tested
class DecrementLoop(Loop):
    """
    Loop ending in a decrement and conditional jump.
    
    Example:
    
    .. code-block:: asm
    
        loop_lbl:
           {code}
           dec <cnt>
           jnz loop_lbl
    
    where cnt is the loop counter.
    """

    def __init__(self, lbl="loop") -> None:
        super().__init__()
        self.lbl = lbl
        self.lbl_regex = r"^\s*(?P<label>[\w\.]+)\s*:(?P<remainder>.*)$"
        self.end_regex = (
            r"^\s*dec\s+(?P<cnt>\w+)",
            rf"^\s*jnz\s+{lbl}",
        )

    def start(
        self,
        loop_cnt,
        indentation=0,
        fixup=0,
        unroll=1,
        jump_if_empty=None,
        preamble_code=None,
        body_code=None,
        postamble_code=None,
        register_aliases=None,
    ):
        """Emit starting instruction(s) and jump label for loop"""
        indent = " " * indentation
        if unroll > 1:
            assert unroll in [1, 2, 4, 8, 16, 32]
            yield f"{indent}shr {loop_cnt}, {int(math.log2(unroll))}"
        if fixup != 0:
            assert isinstance(fixup, int)
            yield f"{indent}sub {loop_cnt}, {fixup}"
        if jump_if_empty is not None:
            yield f"{indent}test {loop_cnt}, {loop_cnt}"
            yield f"{indent}jz {jump_if_empty}"
        yield f"{self.lbl}:"

    def end(self, other, indentation=0):
        """Emit decrement-and-branch at the end of the loop"""
        indent = " " * indentation
        lbl_start = self.lbl
        
        yield f"{indent}dec {other['cnt']}"
        yield f"{indent}jnz {lbl_start}"


# TODO: Not Tested 
class SubLoop(Loop):
    """
    Loop ending in a subtraction and conditional jump.
    
    Example:
    
    .. code-block:: asm
    
        loop_lbl:
           {code}
           sub <cnt>, <imm>
           jnz loop_lbl
    """

    def __init__(self, lbl="loop") -> None:
        super().__init__()
        self.lbl = lbl
        self.lbl_regex = r"^\s*(?P<label>[\w\.]+)\s*:(?P<remainder>.*)$"
        self.end_regex = (
            r"^\s*sub\s+(?P<cnt>\w+),\s*(?P<imm>[\$]?\d+)",
            rf"^\s*jnz\s+{lbl}",
        )

    def start(
        self,
        loop_cnt,
        indentation=0,
        fixup=0,
        unroll=1,
        jump_if_empty=None,
        preamble_code=None,
        body_code=None,
        postamble_code=None,
        register_aliases=None,
    ):
        """Emit starting instruction(s) and jump label for loop"""
        indent = " " * indentation
        if unroll > 1:
            assert unroll in [1, 2, 4, 8, 16, 32]
            yield f"{indent}shr {loop_cnt}, {int(math.log2(unroll))}"
        if fixup != 0:
            assert isinstance(fixup, int)
            fixup = simplify(f"{fixup} * ({self.additional_data['imm']})")
            yield f"{indent}sub {loop_cnt}, {fixup}"
        if jump_if_empty is not None:
            yield f"{indent}test {loop_cnt}, {loop_cnt}"
            yield f"{indent}jz {jump_if_empty}"
        yield f"{self.lbl}:"

    def end(self, other, indentation=0):
        """Emit subtract-and-branch at the end of the loop"""
        indent = " " * indentation
        lbl_start = self.lbl
        
        yield f"{indent}sub {other['cnt']}, {other['imm']}"
        yield f"{indent}jnz {lbl_start}"


class Instruction:
    """Base instruction class for x86-64"""

    class ParsingException(Exception):
        """An attempt to parse an assembly line as a specific instruction failed"""
        
        def __init__(self, err=None):
            super().__init__(err)

    def __init__(
        self, *, mnemonic, arg_types_in=None, arg_types_in_out=None, arg_types_out=None
    ):
        
        if arg_types_in is None:
            arg_types_in = []
        if arg_types_out is None:
            arg_types_out = []
        if arg_types_in_out is None:
            arg_types_in_out = []

        self.mnemonic = mnemonic

        self.args_out_combinations = None
        self.args_in_combinations = None
        self.args_in_out_combinations = None
        self.args_in_out_different = None
        self.args_in_inout_different = None

        self.arg_types_in = arg_types_in
        self.arg_types_out = arg_types_out
        self.arg_types_in_out = arg_types_in_out
        self.num_in = len(arg_types_in)
        self.num_out = len(arg_types_out)
        self.num_in_out = len(arg_types_in_out)

        self.args_out_restrictions = [None for _ in range(self.num_out)]
        self.args_in_restrictions = [None for _ in range(self.num_in)]
        self.args_in_out_restrictions = [None for _ in range(self.num_in_out)]

        self.args_in = []
        self.args_out = []
        self.args_in_out = []

        self.addr = None
        self.increment = None
        self.pre_index = None
        self.offset_adjustable = True

        self.immediate = None
        self.datatype = None
        self.index = None
        self.flag = None
        self.scale = None
        self.displacement = None

    def extract_read_writes(self):
        """Extracts 'reads'/'writes' clauses from the source line of the instruction"""
        
        src_line = self.source_line

        def hint_register_name(tag):
            return f"hint_{tag}"

        def add_memory_write(tag):
            self.num_out += 1
            self.args_out_restrictions.append(None)
            self.args_out.append(hint_register_name(tag))
            self.arg_types_out.append(RegisterType.HINT)

        def add_memory_read(tag):
            self.num_in += 1
            self.args_in_restrictions.append(None)
            self.args_in.append(hint_register_name(tag))
            self.arg_types_in.append(RegisterType.HINT)

        write_tags = src_line.tags.get("writes", [])
        read_tags = src_line.tags.get("reads", [])

        if not isinstance(write_tags, list):
            write_tags = [write_tags]

        if not isinstance(read_tags, list):
            read_tags = [read_tags]

        for w in write_tags:
            add_memory_write(w)

        for r in read_tags:
            add_memory_read(r)

        return self

    def global_parsing_cb(self, a, log=None):
        """Parsing callback triggered after DataFlowGraph parsing"""
        return False

    def global_fusion_cb(self, a, log=None):
        """Fusion callback triggered after DataFlowGraph parsing"""
        return False

    def write(self):
        """Write the instruction"""
        args = self.args_out + self.args_in_out + self.args_in
        return self.mnemonic + " " + ", ".join(args)

    @staticmethod
    def unfold_abbrevs(mnemonic):
        """Unfold abbreviations in mnemonic"""
        # Handle various data type specifications
        # e.g., <dt> -> b|w|d|q for byte/word/dword/qword
        # or pd|ps|sd|ss for packed/scalar double/single
        if mnemonic.count("<dt") > 1:
            for i in range(mnemonic.count("<dt")):
                mnemonic = re.sub(
                    f"<dt{i}>",
                    f"(?P<datatype{i}>(?:pd|ps|sd|ss|b|w|d|q|dq))",
                    mnemonic,
                )
        else:
            mnemonic = re.sub(
                "<dt>", "(?P<datatype>(?:pd|ps|sd|ss|b|w|d|q|dq))", mnemonic
            )
        return mnemonic

    def _is_instance_of(self, inst_list):
        for inst in inst_list:
            if isinstance(self, inst):
                return True
        return False

    # Load/store classification
    def is_simd_load(self):
        """Indicates if an instruction is a SIMD load instruction"""
        return self._is_instance_of([Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups])

    def is_simd_store(self):
        """Indicates if an instruction is a SIMD store instruction"""
        return self._is_instance_of([Vmovdqa_store, Vmovdqu_store, Vmovapd_store, 
                                     Vmovupd_store, Vmovaps_store, Vmovups_store])

    def is_scalar_load(self):
        """Indicates if an instruction is a scalar load instruction"""
        return self._is_instance_of([Mov_load])

    def is_scalar_store(self):
        """Indicates if an instruction is a scalar store instruction"""
        return self._is_instance_of([Mov_store])

    def is_load(self):
        """Indicates if an instruction is a load instruction"""
        return self.is_simd_load() or self.is_scalar_load()

    def is_store(self):
        """Indicates if an instruction is a store instruction"""
        return self.is_simd_store() or self.is_scalar_store()

    def is_load_store_instruction(self):
        """Indicates if an instruction is a load or store instruction"""
        return self.is_load() or self.is_store()

    @classmethod
    def make(cls, src):
        """Abstract factory method parsing a string into an instruction instance"""

    @staticmethod
    def build(c: any, src: str, mnemonic: str, **kwargs: list) -> "Instruction":
        """Attempt to parse a string as an instance of an instruction"""
        
        if src.split()[0] not in [mnemonic.split()[0], mnemonic]:
            raise Instruction.ParsingException("Mnemonic does not match")

        obj = c(mnemonic=mnemonic, **kwargs)

        mnemonic = Instruction.unfold_abbrevs(obj.mnemonic)

        expected_args = obj.num_in + obj.num_out + obj.num_in_out
        regexp_txt = rf"^\s*{mnemonic.split()[0]}"
        if expected_args > 0:
            regexp_txt += r"\s+"
        regexp_txt += r",\s*".join([r"(\S+)" for _ in range(expected_args)])
        regexp = re.compile(regexp_txt)

        p = regexp.match(src)
        if p is None:
            raise Instruction.ParsingException(
                f"Doesn't match basic instruction template {regexp_txt}"
            )

        operands = list(p.groups())

        if obj.num_out > 0:
            obj.args_out = operands[: obj.num_out]
            idx_args_in = obj.num_out
        elif obj.num_in_out > 0:
            obj.args_in_out = operands[: obj.num_in_out]
            idx_args_in = obj.num_in_out
        else:
            idx_args_in = 0

        obj.args_in = operands[idx_args_in:]

        if not len(obj.args_in) == obj.num_in:
            raise FatalParsingException(
                f"Something wrong parsing {src}: Expect {obj.num_in} input,"
                f" but got {len(obj.args_in)} ({obj.args_in})"
            )

        return obj

    @staticmethod
    def parser(src_line):
        """Global factory method parsing an assembly line into an instance
        of a subclass of Instruction"""
        insts = []
        exceptions = {}
        instnames = []

        src = src_line.text.strip()

        # Iterate through all derived classes and call their parser
        for inst_class in Instruction.all_subclass_leaves:
            try:
                inst = inst_class.make(src)
                instnames = [inst_class.__name__]
                insts = [inst]
                break
            except Instruction.ParsingException as e:
                exceptions[inst_class.__name__] = e

        for i in insts:
            i.source_line = src_line
            i.extract_read_writes()

        if len(insts) == 0:
            logging.error("Failed to parse instruction %s", src)
            logging.error("A list of attempted parsers and their exceptions follows.")
            for i, e in exceptions.items():
                msg = f"* {i + ':':20s} {e}"
                logging.error(msg)
            raise Instruction.ParsingException(
                f"Couldn't parse {src}\nYou may need to add support "
                "for a new instruction (variant)?"
            )

        logging.debug("Parsing result for '%s': %s", src, instnames)
        return insts

    def __repr__(self):
        return self.write()

# TODO: This is super bad. X86 understands ATT and INTEL syntaxes.
# Current one is dirty intel syntax since did not find good lang grammer.
# In Good world, we should have separate parsers for both syntaxes.
class X86Instruction(Instruction):
    """Abstract class representing x86-64 instructions with pattern-based parsing"""

    PARSERS = {}

    # ISA extension(s) this instruction belongs to. Subclasses override.
    extensions = {X86Extension.BASE}

    @staticmethod
    def _unfold_pattern(src):
        """Unfold instruction pattern into regex"""
        
        # Step 1: Protect literals that will become regex metacharacters
        # Replace memory addressing brackets and other operators with markers
        # Do this BEFORE creating regex groups to avoid conflicts
        src = src.replace("[", "LBRACKET")
        src = src.replace("]", "RBRACKET")
        src = src.replace("+", "PLUS")
        src = src.replace(" ", "SPACE")
        
        # Step 2: Replace register placeholders with regex groups
        def pattern_transform(g):
            full_name = g.group(1) + g.group(2)  # e.g., "xsrc1"
            # Leave non-register placeholders to their dedicated handlers.
            # Otherwise, patterns like <imm> would be turned into a register group
            # and later corrupted when the <imm> placeholder replacer runs.
            if full_name.startswith("imm") or full_name.startswith("scale") or full_name.startswith("dt"):
                return g.group(0)
            return (
                f"(?P<{full_name}>%?[a-z][a-z0-9_]+)"
            )

        src = re.sub(r"<([a-zA-Z])(\w+)>", pattern_transform, src)

        # Step 3: Replace immediate and scale placeholders
        def replace_placeholders(src, mnemonic_key, regexp, group_name):
            pattern = f"<{mnemonic_key}>"
            cnt = src.count(f"<{mnemonic_key}")
            if cnt > 1:
                for i in range(cnt):
                    pattern_i = f"<{mnemonic_key}{i}>"
                    src = re.sub(pattern_i, f"(?P<{group_name}{i}>{regexp})", src)
            else:
                src = re.sub(pattern, f"(?P<{group_name}>{regexp})", src)
            return src

        imm_pattern = r"[\$]?(?:0x)?[0-9a-fA-F]+"
        scale_pattern = r"[1248]"
        
        src = replace_placeholders(src, "imm", imm_pattern, "imm")
        src = replace_placeholders(src, "scale", scale_pattern, "scale")

        # Step 4: Replace markers with regex patterns including flexible spacing
        # Now it's safe because all regex character classes are already created
        src = src.replace("LBRACKET", r"\s*\[\s*")
        src = src.replace("RBRACKET", r"\s*\]\s*")
        src = src.replace("PLUS", r"\s*\+\s*")
        src = src.replace(",", r"\s*,\s*")
        src = src.replace("SPACE", r"\s+")

        # Step 5: Add anchors and optional comment
        src = r"\s*" + src + r"\s*(?:#.*)?\Z"
        return src

    @staticmethod
    def _build_parser(src):
        regexp_txt = X86Instruction._unfold_pattern(src)
        regexp = re.compile(regexp_txt)

        def _parse(line):
            regexp_result = regexp.match(line)
            if regexp_result is None:
                raise Instruction.ParsingException(
                    f"Does not match instruction pattern {src}"
                )
            res = regexp_result.groupdict()
            return res

        return _parse

    @staticmethod
    def get_parser(pattern):
        """Build parser for given x86 instruction pattern"""
        if pattern in X86Instruction.PARSERS:
            return X86Instruction.PARSERS[pattern]
        parser = X86Instruction._build_parser(pattern)
        X86Instruction.PARSERS[pattern] = parser
        return parser

    @cache
    def __infer_register_type(ptrn):
        """Infer register type from pattern name"""
        first_char = ptrn[0].upper()
        if first_char in ["R", "E"]:  # rax, eax, etc.
            return RegisterType.GPR
        if first_char in ["X", "Y", "Z"]:  # xmm, ymm, zmm
            return RegisterType.SIMD
        if first_char in ["T"]:
            return RegisterType.HINT
        raise FatalParsingException(f"Unknown pattern: {ptrn}")

    _infer_register_type = staticmethod(__infer_register_type)

    def __init__(
        self,
        pattern,
        *,
        inputs=None,
        outputs=None,
        in_outs=None,
        modifiesFlags=False,
        dependsOnFlags=False,
    ):
        
        self.mnemonic = pattern.split()[0]

        if inputs is None:
            inputs = []
        if outputs is None:
            outputs = []
        if in_outs is None:
            in_outs = []
        
        arg_types_in = [X86Instruction._infer_register_type(r) for r in inputs]
        arg_types_out = [X86Instruction._infer_register_type(r) for r in outputs]
        arg_types_in_out = [X86Instruction._infer_register_type(r) for r in in_outs]

        if modifiesFlags:
            arg_types_out += [RegisterType.FLAGS]
            outputs += ["flags"]

        if dependsOnFlags:
            arg_types_in += [RegisterType.FLAGS]
            inputs += ["flags"]

        super().__init__(
            mnemonic=pattern,
            arg_types_in=arg_types_in,
            arg_types_out=arg_types_out,
            arg_types_in_out=arg_types_in_out,
        )

        self.inputs = inputs
        self.outputs = outputs
        self.in_outs = in_outs
        self.pattern = pattern

        assert len(inputs) == len(arg_types_in)
        self.pattern_inputs = list(zip(inputs, arg_types_in))
        assert len(outputs) == len(arg_types_out)
        self.pattern_outputs = list(zip(outputs, arg_types_out))
        assert len(in_outs) == len(arg_types_in_out)
        self.pattern_in_outs = list(zip(in_outs, arg_types_in_out))

    @staticmethod
    def _to_reg(ty, s):
        """Convert pattern variable to register name"""
        # Strip % prefix if present (AT&T syntax)
        s = s.lstrip('%')
        return s

    @staticmethod
    def _instantiate_pattern(s, ty, arg, out):
        """Replace pattern variable with actual register"""
        arg = arg.lstrip('%')
        res = out.replace(f"<{s}>", arg)
        if res == out:
            raise FatalParsingException(f"Failed to replace <{s}> by {arg} in {out}!")
        return res

    @staticmethod
    def build_core(obj, res):
        """Build instruction from parsed components"""
        
        def group_to_attribute(group_name, attr_name, f=None):
            def f_default(x):
                return x

            if f is None:
                f = f_default
            
            if group_name in res.keys():
                setattr(obj, attr_name, f(res[group_name]))

        group_to_attribute("datatype", "datatype", lambda x: x.lower())
        group_to_attribute("imm", "immediate", lambda x: x.replace("$", ""))
        group_to_attribute("scale", "scale", int)

        for s, ty in obj.pattern_inputs:
            if ty == RegisterType.FLAGS:
                obj.args_in.append("flags")
            else:
                obj.args_in.append(X86Instruction._to_reg(ty, res[s]))
        
        for s, ty in obj.pattern_outputs:
            if ty == RegisterType.FLAGS:
                obj.args_out.append("flags")
            else:
                obj.args_out.append(X86Instruction._to_reg(ty, res[s]))

        for s, ty in obj.pattern_in_outs:
            obj.args_in_out.append(X86Instruction._to_reg(ty, res[s]))

    @staticmethod
    def build(c, src):
        """Build instruction instance from source string"""
        pattern = getattr(c, "pattern")
        inputs = getattr(c, "inputs", []).copy()
        outputs = getattr(c, "outputs", []).copy()
        in_outs = getattr(c, "in_outs", []).copy()
        modifies_flags = getattr(c, "modifiesFlags", False)
        depends_on_flags = getattr(c, "dependsOnFlags", False)

        if isinstance(src, str):
            if src.split()[0] != pattern.split()[0]:
                raise Instruction.ParsingException("Mnemonic does not match")
            res = X86Instruction.get_parser(pattern)(src)
        else:
            assert isinstance(src, dict)
            res = src

        obj = c(
            pattern,
            inputs=inputs,
            outputs=outputs,
            in_outs=in_outs,
            modifiesFlags=modifies_flags,
            dependsOnFlags=depends_on_flags,
        )

        X86Instruction.build_core(obj, res)
        return obj

    @classmethod
    def make(cls, src):
        return X86Instruction.build(cls, src)

    def write(self):
        """Write instruction to assembly string"""
        out = self.pattern
        ll = (
            list(zip(self.args_in, self.pattern_inputs))
            + list(zip(self.args_out, self.pattern_outputs))
            + list(zip(self.args_in_out, self.pattern_in_outs))
        )
        for arg, (s, ty) in ll:
            if ty == RegisterType.FLAGS:
                continue
            out = X86Instruction._instantiate_pattern(s, ty, arg, out)

        # Replace immediate value
        if self.immediate is not None:
            out = out.replace("<imm>", f"${self.immediate}")
        
        if self.scale is not None:
            out = out.replace("<scale>", str(self.scale))

        return out


####################################################################################
#                                                                                  #
#                          Common x86-64 Instructions                              #
#                                                                                  #
####################################################################################
# TODO: This is really is unmanageably large.
# Idea : We can use table-gen to backend to generate all these files and just import here.

class nop(X86Instruction):
    """NOP instruction"""
    extensions = {X86Extension.BASE}
    pattern = "nop"


# Scalar integer arithmetic
class Add(X86Instruction):
    """ADD instruction - adds two integers"""
    extensions = {X86Extension.BASE}
    pattern = "add <rsrc>, <rdst>"
    inputs = ["rsrc"]
    in_outs = ["rdst"]
    modifiesFlags = True


class Sub(X86Instruction):
    """SUB instruction - subtracts two integers"""
    extensions = {X86Extension.BASE}
    pattern = "sub <rsrc>, <rdst>"
    inputs = ["rsrc"]
    in_outs = ["rdst"]
    modifiesFlags = True


class Imul(X86Instruction):
    """IMUL instruction - signed multiply"""
    extensions = {X86Extension.BASE}
    pattern = "imul <rsrc>, <rdst>"
    inputs = ["rsrc"]
    in_outs = ["rdst"]
    modifiesFlags = True


class Mov(X86Instruction):
    """MOV instruction - move data"""
    extensions = {X86Extension.BASE}
    pattern = "mov <rsrc>, <rdst>"
    inputs = ["rsrc"]
    outputs = ["rdst"]


# Memory operations (simplified - actual x86 has complex addressing modes)
class Mov_load(X86Instruction):
    """MOV load from memory"""
    extensions = {X86Extension.BASE}
    pattern = "mov [<rbase>], <rdst>"
    inputs = ["rbase"]
    outputs = ["rdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Mov_store(X86Instruction):
    """MOV store to memory"""
    extensions = {X86Extension.BASE}
    pattern = "mov <rsrc>, [<rbase>]"
    inputs = ["rsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


# AVX/AVX2 SIMD instructions
class Vpaddd(X86Instruction):
    """VPADDD - packed add doubleword"""
    extensions = {X86Extension.AVX2}
    pattern = "vpaddd <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpsubd(X86Instruction):
    """VPSUBD - packed subtract doubleword"""
    extensions = {X86Extension.AVX2}
    pattern = "vpsubd <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpmulld(X86Instruction):
    """VPMULLD - packed multiply doubleword"""
    extensions = {X86Extension.AVX2}
    pattern = "vpmulld <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpmuludq(X86Instruction):
    """VPMULUDQ - packed multiply unsigned doubleword to qword"""
    extensions = {X86Extension.AVX2}
    pattern = "vpmuludq <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpxor(X86Instruction):
    """VPXOR - packed XOR"""
    extensions = {X86Extension.AVX}
    pattern = "vpxor <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpand(X86Instruction):
    """VPAND - packed AND"""
    extensions = {X86Extension.AVX}
    pattern = "vpand <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpor(X86Instruction):
    """VPOR - packed OR"""
    extensions = {X86Extension.AVX}
    pattern = "vpor <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


# AVX move instructions
class Vmovdqa(X86Instruction):
    """VMOVDQA - move aligned packed integer"""
    extensions = {X86Extension.AVX}
    pattern = "vmovdqa [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovdqa_store(X86Instruction):
    """VMOVDQA store - store aligned packed integer"""
    extensions = {X86Extension.AVX}
    pattern = "vmovdqa <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovdqu(X86Instruction):
    """VMOVDQU - move unaligned packed integer"""
    extensions = {X86Extension.AVX}
    pattern = "vmovdqu [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovdqu_store(X86Instruction):
    """VMOVDQU store - store unaligned packed integer"""
    extensions = {X86Extension.AVX}
    pattern = "vmovdqu <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovapd(X86Instruction):
    """VMOVAPD - move aligned packed double"""
    extensions = {X86Extension.AVX}
    pattern = "vmovapd [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovapd_store(X86Instruction):
    """VMOVAPD store"""
    extensions = {X86Extension.AVX}
    pattern = "vmovapd <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovupd(X86Instruction):
    """VMOVUPD - move unaligned packed double"""
    extensions = {X86Extension.AVX}
    pattern = "vmovupd [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovupd_store(X86Instruction):
    """VMOVUPD store"""
    extensions = {X86Extension.AVX}
    pattern = "vmovupd <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovaps(X86Instruction):
    """VMOVAPS - move aligned packed single"""
    extensions = {X86Extension.AVX}
    pattern = "vmovaps [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovaps_store(X86Instruction):
    """VMOVAPS store"""
    extensions = {X86Extension.AVX}
    pattern = "vmovaps <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovups(X86Instruction):
    """VMOVUPS - move unaligned packed single"""
    extensions = {X86Extension.AVX}
    pattern = "vmovups [<rbase>], <xdst>"
    inputs = ["rbase"]
    outputs = ["xdst"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[0]
        obj.increment = None
        obj.pre_index = None
        return obj


class Vmovups_store(X86Instruction):
    """VMOVUPS store"""
    extensions = {X86Extension.AVX}
    pattern = "vmovups <xsrc>, [<rbase>]"
    inputs = ["xsrc", "rbase"]

    @classmethod
    def make(cls, src):
        obj = X86Instruction.build(cls, src)
        obj.addr = obj.args_in[1]
        obj.increment = None
        obj.pre_index = None
        return obj


# Shuffle/permute instructions
class Vpshufb(X86Instruction):
    """VPSHUFB - packed shuffle bytes"""
    extensions = {X86Extension.AVX}
    pattern = "vpshufb <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


class Vpshufd(X86Instruction):
    """VPSHUFD - shuffle packed doublewords"""
    extensions = {X86Extension.AVX}
    pattern = "vpshufd <imm>, <xsrc>, <xdst>"
    inputs = ["xsrc"]
    outputs = ["xdst"]


class Vperm2i128(X86Instruction):
    """VPERM2I128 - permute 128-bit integer values"""
    extensions = {X86Extension.AVX2}
    pattern = "vperm2i128 <imm>, <xsrc1>, <xsrc2>, <xdst>"
    inputs = ["xsrc1", "xsrc2"]
    outputs = ["xdst"]


# Shift instructions
class Vpsllq(X86Instruction):
    """VPSLLQ - packed shift left logical qword"""
    extensions = {X86Extension.AVX}
    pattern = "vpsllq <imm>, <xsrc>, <xdst>"
    inputs = ["xsrc"]
    outputs = ["xdst"]


class Vpsrlq(X86Instruction):
    """VPSRLQ - packed shift right logical qword"""
    extensions = {X86Extension.AVX}
    pattern = "vpsrlq <imm>, <xsrc>, <xdst>"
    inputs = ["xsrc"]
    outputs = ["xdst"]


class Vpsraq(X86Instruction):
    """VPSRAQ - packed shift right arithmetic qword (AVX-512)"""
    extensions = {X86Extension.AVX512}
    pattern = "vpsraq <imm>, <xsrc>, <xdst>"
    inputs = ["xsrc"]
    outputs = ["xdst"]


# Returns the list of all subclasses of a class which don't have
# subclasses themselves
def all_subclass_leaves(c):
    """Get all leaf subclasses (classes with no further subclasses)"""
    sub = c.__subclasses__()
    if len(sub) == 0:
        return [c]
    res = []
    for d in sub:
        res += all_subclass_leaves(d)
    return res


Instruction.all_subclass_leaves = all_subclass_leaves(Instruction)

# This is must have function for operation
def find_class(src):
    """Find the instruction class for a given instruction object or string"""
    if isinstance(src, str):
        return None
    return src.__class__

################################################################################
#                                                                              #
#                          Not best of Composition                             #
#                          Rewrite                                             #
################################################################################
def _llvm_mc_attr_for_extensions(enabled: set[X86Extension]) -> str:
    # Keep this simple: it is used primarily by the selftest toolchain.
    if X86Extension.AVX512 in enabled:
        return "avx512f"
    if X86Extension.AVX2 in enabled:
        return "avx2"
    if X86Extension.AVX in enabled:
        return "avx"
    return ""


def _make_filtered_parser(leaf_classes):
    def parser(src_line):
        insts = []
        exceptions = {}
        instnames = []

        src = src_line.text.strip()

        for inst_class in leaf_classes:
            try:
                inst = inst_class.make(src)
                instnames = [inst_class.__name__]
                insts = [inst]
                break
            except Instruction.ParsingException as e:
                exceptions[inst_class.__name__] = e

        for i in insts:
            i.source_line = src_line
            i.extract_read_writes()

        if len(insts) == 0:
            logging.error("Failed to parse instruction %s", src)
            logging.error("A list of attempted parsers and their exceptions follows.")
            for i, e in exceptions.items():
                msg = f"* {i + ':':20s} {e}"
                logging.error(msg)
            raise Instruction.ParsingException(
                f"Couldn't parse {src}\nYou may need to add support "
                "for a new instruction (variant)?"
            )

        logging.debug("Parsing result for '%s': %s", src, instnames)
        return insts

    return parser


def make_arch(*, extensions=None):
    """Create an x86-64 architecture object by composing ISA extensions.

    This returns a lightweight object suitable to pass as the `arch` argument to
    `Slothy(arch, target)`.

    The existing module-level architecture remains the "maximal" ISA and stays
    backward compatible.
    """

    enabled = X86Extension.parse_many(extensions)

    leaf_classes = [
        c
        for c in Instruction.all_subclass_leaves
        if len(getattr(c, "extensions", {X86Extension.BASE}).intersection(enabled)) > 0
    ]

    class _InstructionView(Instruction):
        pass

    _InstructionView.parser = staticmethod(_make_filtered_parser(leaf_classes))

    base_module = sys.modules[__name__]

    class _ArchView:
        def __init__(self):
            self.arch_name = arch_name
            self.RegisterType = RegisterType
            self.Loop = Loop
            self.SourceLine = SourceLine
            self.Instruction = _InstructionView
            self.enabled_extensions = enabled

            self.llvm_mca_arch = llvm_mca_arch
            self.llvm_mc_arch = llvm_mc_arch
            self.llvm_mc_attr = _llvm_mc_attr_for_extensions(enabled)
            self.unicorn_arch = unicorn_arch
            self.unicorn_mode = unicorn_mode

        def __getattr__(self, name):
            return getattr(base_module, name)

        def __repr__(self):
            exts = "+".join(sorted(e.value for e in self.enabled_extensions))
            return f"<x86_64 arch {exts}>"

    return _ArchView()


# Convenience pre-built combinations.
ARCH_BASE = make_arch(extensions=[X86Extension.BASE])
ARCH_AVX = make_arch(extensions=[X86Extension.BASE, X86Extension.AVX])
ARCH_AVX2 = make_arch(extensions=[X86Extension.BASE, X86Extension.AVX, X86Extension.AVX2])
ARCH_AVX512 = make_arch(
    extensions=[X86Extension.BASE, X86Extension.AVX, X86Extension.AVX2, X86Extension.AVX512]
)
