# Copyright (c) 2025
# SPDX-License-Identifier: MIT

"""x86-64 architecture support for SLOTHY.

The x86-64 target is split into:
- `x86_64_base`: ISA parsing + instruction classes
- Microarchitecture models (table-driven):
	- `intel_sapphire_rapids`
	- `intel_skylake`
"""

from . import microarch as microarch
from . import x86_64_base as x86_64_base

from . import intel_sapphire_rapids as intel_sapphire_rapids
from . import intel_skylake as intel_skylake

__all__ = [
		"microarch",
		"x86_64_base",
		"intel_sapphire_rapids",
		"intel_skylake",
]