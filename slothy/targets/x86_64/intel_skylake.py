# Copyright (c) 2025
# SPDX-License-Identifier: MIT

"""Experimental Intel Skylake microarchitecture model for SLOTHY.

This is intentionally table-driven and mirrors the Sapphire Rapids module.
It is primarily meant as an example target to make adding new x86-64
microarchitectures straightforward.
"""

from __future__ import annotations

from enum import Enum

from slothy.targets.x86_64.microarch import (
    make_get_inverse_throughput,
    make_get_latency,
    make_get_units,
)
from slothy.targets.x86_64.x86_64_base import (
    Add,
    Sub,
    Imul,
    Mov,
    Mov_load,
    Mov_store,
    Vpaddd,
    Vpsubd,
    Vpmulld,
    Vpmuludq,
    Vpxor,
    Vpand,
    Vpor,
    Vmovdqa,
    Vmovdqa_store,
    Vmovdqu,
    Vmovdqu_store,
    Vmovapd,
    Vmovapd_store,
    Vmovupd,
    Vmovupd_store,
    Vmovaps,
    Vmovaps_store,
    Vmovups,
    Vmovups_store,
    Vpshufb,
    Vpshufd,
    Vperm2i128,
    Vpsllq,
    Vpsrlq,
    Vpsraq,
    nop,
)

# Issue rate (uops/cycle) used as a rough knob by some heuristics.
issue_rate = 4

# LLVM MCA target name for performance simulation.
llvm_mca_target = "skylake"


class ExecutionUnit(Enum):
    """Skylake execution ports (simplified)."""

    P0 = 0
    P1 = 1
    P2 = 2
    P3 = 3
    P4 = 4
    P5 = 5
    P6 = 6
    P7 = 7

    def __repr__(self):
        return self.name

    @classmethod
    def INT_ALU(cls):
        return [cls.P0, cls.P1, cls.P5, cls.P6]

    @classmethod
    def INT_MUL(cls):
        return cls.P1

    @classmethod
    def LOAD_UNITS(cls):
        return [cls.P2, cls.P3]

    @classmethod
    def STORE_UNITS(cls):
        # Store data + store address.
        return [cls.P4, cls.P7]

    @classmethod
    def VEC_ALU(cls):
        return [cls.P0, cls.P1, cls.P5]

    @classmethod
    def VEC_MUL(cls):
        return [cls.P0, cls.P1]

    @classmethod
    def VEC_SHUFFLE(cls):
        return [cls.P5]


def add_further_constraints(slothy):
    if slothy.config.constraints.functional_only:
        return


def has_min_max_objective(config):
    _ = config
    return False


def get_min_max_objective(slothy):
    _ = slothy
    return


execution_units = {
    (Add, Sub): ExecutionUnit.INT_ALU(),
    Imul: ExecutionUnit.INT_MUL(),
    Mov: ExecutionUnit.INT_ALU(),

    Mov_load: ExecutionUnit.LOAD_UNITS(),
    Mov_store: ExecutionUnit.STORE_UNITS(),

    (Vpaddd, Vpsubd): ExecutionUnit.VEC_ALU(),
    (Vpmulld, Vpmuludq): ExecutionUnit.VEC_MUL(),
    (Vpxor, Vpand, Vpor): ExecutionUnit.VEC_ALU(),

    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): ExecutionUnit.LOAD_UNITS(),
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store, Vmovaps_store, Vmovups_store): ExecutionUnit.STORE_UNITS(),

    (Vpshufb, Vpshufd, Vperm2i128): ExecutionUnit.VEC_SHUFFLE(),
    (Vpsllq, Vpsrlq, Vpsraq): ExecutionUnit.VEC_ALU(),

    nop: ExecutionUnit.INT_ALU(),
}


# NOTE: Keep these integers for OR-Tools.
inverse_throughput = {
    (Add, Sub): 1,
    Imul: 1,
    Mov: 1,

    Mov_load: 1,
    Mov_store: 1,

    (Vpaddd, Vpsubd): 1,
    (Vpmulld, Vpmuludq): 1,
    (Vpxor, Vpand, Vpor): 1,

    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): 1,
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store, Vmovaps_store, Vmovups_store): 1,

    Vpshufb: 1,
    Vpshufd: 1,
    Vperm2i128: 2,

    (Vpsllq, Vpsrlq, Vpsraq): 1,

    nop: 1,
}


default_latencies = {
    (Add, Sub): 1,
    Imul: 3,
    Mov: 1,

    Mov_load: 5,
    Mov_store: 1,

    (Vpaddd, Vpsubd): 1,
    Vpmulld: 5,
    Vpmuludq: 5,
    (Vpxor, Vpand, Vpor): 1,

    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): 5,
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store, Vmovaps_store, Vmovups_store): 1,

    Vpshufb: 1,
    Vpshufd: 1,
    Vperm2i128: 2,

    (Vpsllq, Vpsrlq, Vpsraq): 1,

    nop: 0,
}


get_latency = make_get_latency(default_latencies)
get_units = make_get_units(execution_units)
get_inverse_throughput = make_get_inverse_throughput(inverse_throughput)
