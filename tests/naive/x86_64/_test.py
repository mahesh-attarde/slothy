#
# Copyright (c) 2025
# SPDX-License-Identifier: MIT
# Author : Mahesh Attarde <mahesh.iiith@gmail.com>

from common.OptimizationRunner import OptimizationRunner

import slothy.targets.x86_64.x86_64_base as Arch_X86_64
import slothy.targets.x86_64.intel_sapphire_rapids as Target_SapphireRapids
import slothy.targets.x86_64.intel_skylake as Target_Skylake


class Instructions(OptimizationRunner):
	def __init__(self, arch=Arch_X86_64, target=Target_SapphireRapids):
		super().__init__("instructions", base_dir="tests", arch=arch, target=target)

	def core(self, slothy):
		# Parse-coverage style test: keep order, keep registers stable.
		slothy.config.allow_useless_instructions = False
		slothy.config.constraints.allow_reordering = False
		slothy.config.constraints.allow_renaming = False
		slothy.config.variable_size = True
		slothy.config.constraints.stalls_first_attempt = 256
		# Mark all written registers as live-out to avoid useless-instruction warnings.
		slothy.config.outputs = [
			"rbx",
			"rdx",
			"rdi",
			"r9",
			"rax",
			"flags",
			"xmm2",
			"xmm5",
			"xmm7",
			"xmm1",
		]
		slothy.config.selftest = False
		slothy.optimize(start="start", end="end")


class X86Simple0(OptimizationRunner):
	def __init__(self, arch=Arch_X86_64, target=Target_SapphireRapids):
		name = "x86_simple0"
		infile = name

		super().__init__(
			infile, name, rename=True, arch=arch, target=target, base_dir="tests"
		)

	def core(self, slothy):
		slothy.config.variable_size = True
		slothy.config.constraints.stalls_first_attempt = 64
		slothy.config.outputs = ["xmm6"]
		slothy.config.allow_useless_instructions = False
		slothy.config.selftest = False
		slothy.optimize(start="start", end="end")


test_instances = [
	Instructions(),
	Instructions(target=Target_Skylake),
	X86Simple0(),
	X86Simple0(target=Target_Skylake),
]
