#
# Copyright (c) 2025
# SPDX-License-Identifier: MIT
#

"""
Experimental Intel Sapphire Rapids microarchitecture model for SLOTHY

This model provides performance characteristics for Intel Sapphire Rapids
processors, including:
- Execution unit mappings
- Instruction latencies
# Throughput (reciprocal) values
"""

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

# Issue rate: number of instructions that can be issued per cycle
# Sapphire Rapids can issue up to 6 micro-ops per cycle
issue_rate = 6

# LLVM MCA target name for performance simulation
llvm_mca_target = "sapphirerapids"


class ExecutionUnit(Enum):
    """Enumeration of execution units in Intel Sapphire Rapids model
    
    Sapphire Rapids has a complex out-of-order execution engine with multiple
    execution ports. This is a simplified model focusing on the main functional units.
    """

    # Integer execution units
    INT_ALU_0 = 1     # Port 0 - ALU
    INT_ALU_1 = 2     # Port 1 - ALU
    INT_ALU_5 = 3     # Port 5 - ALU
    INT_ALU_6 = 4     # Port 6 - ALU
    
    # Integer multiply/divide
    INT_MUL = 5       # Port 1 - Multiply
    
    # Load/Store units
    LOAD_0 = 6        # Port 2 - Load
    LOAD_1 = 7        # Port 3 - Load
    STORE_0 = 8       # Port 4 - Store data
    STORE_ADDR = 9    # Port 7 - Store address
    
    # Vector/SIMD units
    VEC_ALU_0 = 10    # Port 0 - Vector ALU
    VEC_ALU_1 = 11    # Port 1 - Vector ALU
    VEC_ALU_5 = 12    # Port 5 - Vector ALU
    
    VEC_MUL_0 = 13    # Port 0 - Vector multiply
    VEC_MUL_1 = 14    # Port 5 - Vector multiply
    
    VEC_SHUFFLE_0 = 15  # Port 5 - Shuffle/permute
    VEC_SHUFFLE_1 = 16  # Port 1 - Shuffle/permute

    def __repr__(self):
        return self.name

    @classmethod
    def INT_ALU(cls):
        """All integer ALU execution units"""
        return [ExecutionUnit.INT_ALU_0, ExecutionUnit.INT_ALU_1, 
                ExecutionUnit.INT_ALU_5, ExecutionUnit.INT_ALU_6]

    @classmethod
    def LOAD_UNITS(cls):
        """All load execution units"""
        return [ExecutionUnit.LOAD_0, ExecutionUnit.LOAD_1]

    @classmethod
    def STORE_UNITS(cls):
        """All store execution units"""
        return [ExecutionUnit.STORE_0, ExecutionUnit.STORE_ADDR]

    @classmethod
    def VEC_ALU(cls):
        """All vector ALU execution units"""
        return [ExecutionUnit.VEC_ALU_0, ExecutionUnit.VEC_ALU_1, ExecutionUnit.VEC_ALU_5]

    @classmethod
    def VEC_MUL(cls):
        """All vector multiply execution units"""
        return [ExecutionUnit.VEC_MUL_0, ExecutionUnit.VEC_MUL_1]

    @classmethod
    def VEC_SHUFFLE(cls):
        """All vector shuffle/permute units"""
        return [ExecutionUnit.VEC_SHUFFLE_0, ExecutionUnit.VEC_SHUFFLE_1]


# Opaque function called by SLOTHY to add further microarchitecture-
# specific constraints which are not encapsulated by the general framework.
def add_further_constraints(slothy):
    """Add Sapphire Rapids-specific constraints"""
    if slothy.config.constraints.functional_only:
        return
    # Add any specific constraints here
    # For example, certain instruction combinations that cannot dual-issue


# Opaque function called by SLOTHY to add further microarchitecture-
# specific objectives.
def has_min_max_objective(config):
    """Indicates if this target has min/max objectives"""
    _ = config
    return False


def get_min_max_objective(slothy):
    """Get min/max objective for this target"""
    _ = slothy
    return


# Mapping of instruction classes to execution units they can use
execution_units = {
    # Scalar integer instructions
    (Add, Sub): ExecutionUnit.INT_ALU(),
    Imul: ExecutionUnit.INT_MUL,
    Mov: ExecutionUnit.INT_ALU(),
    
    # Memory operations
    (Mov_load): ExecutionUnit.LOAD_UNITS(),
    (Mov_store): ExecutionUnit.STORE_UNITS(),
    
    # Vector arithmetic
    (Vpaddd, Vpsubd): ExecutionUnit.VEC_ALU(),
    (Vpmulld, Vpmuludq): ExecutionUnit.VEC_MUL(),
    (Vpxor, Vpand, Vpor): ExecutionUnit.VEC_ALU(),
    
    # Vector loads/stores
    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): ExecutionUnit.LOAD_UNITS(),
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store, 
     Vmovaps_store, Vmovups_store): ExecutionUnit.STORE_UNITS(),
    
    # Shuffle/permute
    (Vpshufb, Vpshufd, Vperm2i128): ExecutionUnit.VEC_SHUFFLE(),
    
    # Shift instructions
    (Vpsllq, Vpsrlq, Vpsraq): ExecutionUnit.VEC_ALU(),
    
    # NOP
    nop: ExecutionUnit.INT_ALU(),
}


# Inverse throughput: number of cycles before the same execution unit
# can start executing another instruction of the same type
# NOTE: OR-Tools requires integer values, so we use 1 for all fast operations
inverse_throughput = {
    # Scalar integer
    (Add, Sub): 1,  # Fast ALU operations
    Imul: 1,        # 1 cycle throughput
    Mov: 1,
    
    # Memory operations
    Mov_load: 1,    # 2 loads per cycle
    Mov_store: 1,   # 1 store per cycle
    
    # Vector arithmetic
    (Vpaddd, Vpsubd): 1,  # Fast vector operations
    (Vpmulld): 1,         # Vector multiply
    (Vpmuludq): 1,
    (Vpxor, Vpand, Vpor): 1,
    
    # Vector loads/stores (256-bit)
    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): 1,
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store,
     Vmovaps_store, Vmovups_store): 1,
    
    # Shuffle/permute
    (Vpshufb): 1,
    (Vpshufd): 1,
    (Vperm2i128): 3,  # Cross-lane operation, higher latency
    
    # Shift instructions
    (Vpsllq, Vpsrlq, Vpsraq): 1,
    
    # NOP
    nop: 1,
}


# Default latencies: number of cycles before the result is available
# for dependent instructions
default_latencies = {
    # Scalar integer
    (Add, Sub): 1,
    Imul: 3,       # 3-cycle latency for 64-bit multiply
    Mov: 1,
    
    # Memory operations
    Mov_load: 5,   # L1 cache hit latency
    Mov_store: 1,  # Store latency (from register to store buffer)
    
    # Vector arithmetic
    (Vpaddd, Vpsubd): 1,
    Vpmulld: 5,    # 256-bit multiply
    Vpmuludq: 5,
    (Vpxor, Vpand, Vpor): 1,
    
    # Vector loads/stores
    (Vmovdqa, Vmovdqu, Vmovapd, Vmovupd, Vmovaps, Vmovups): 5,  # L1 latency
    (Vmovdqa_store, Vmovdqu_store, Vmovapd_store, Vmovupd_store,
     Vmovaps_store, Vmovups_store): 1,
    
    # Shuffle/permute
    Vpshufb: 1,
    Vpshufd: 1,
    Vperm2i128: 3,  # Cross-lane shuffle
    
    # Shift instructions
    (Vpsllq, Vpsrlq, Vpsraq): 1,
    
    # NOP
    nop: 0,
}


# Bind the standard SLOTHY microarch API from the tables.
get_latency = make_get_latency(default_latencies)
get_units = make_get_units(execution_units)
get_inverse_throughput = make_get_inverse_throughput(inverse_throughput)
