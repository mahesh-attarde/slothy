# Copyright (c) 2025
# SPDX-License-Identifier: MIT

"""Helpers for table-driven x86-64 microarchitecture models.

SLOTHY consumes microarchitecture *modules* that expose:
- `get_latency(src, out_idx, dst)`
- `get_units(src)`
- `get_inverse_throughput(src)`

Most targets implement these as table lookups keyed by instruction classes.
This helper centralizes that boilerplate so adding new microarchitectures
(e.g., Skylake, Sapphire Rapids, Zen 4) is mostly defining the tables.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from slothy.helper import lookup_multidict
from slothy.targets.x86_64.x86_64_base import find_class


LatencyOverride = Callable[[Any, int, Any, Any, Any, int], int | tuple[int, Any] | None]


def make_get_latency(
    default_latencies: Mapping[Any, Any],
    *,
    override: LatencyOverride | None = None,
) -> Callable[[Any, int, Any], int | tuple[int, Any]]:
    """Create a `get_latency` function compatible with SLOTHY."""

    def get_latency(src, out_idx, dst):
        instclass_src = find_class(src)
        instclass_dst = find_class(dst)

        latency = lookup_multidict(default_latencies, src, instclass_src)

        if override is not None:
            maybe = override(src, out_idx, dst, instclass_src, instclass_dst, latency)
            if maybe is not None:
                return maybe

        return latency

    return get_latency


def make_get_units(execution_units: Mapping[Any, Any]) -> Callable[[Any], list[Any] | list[list[Any]]]:
    """Create a `get_units` function compatible with SLOTHY."""

    def get_units(src):
        instclass_src = find_class(src)
        units = lookup_multidict(execution_units, src, instclass_src)

        # SLOTHY expects a list of units, or a list-of-lists for multi-unit ops.
        if isinstance(units, list):
            return units
        return [units]

    return get_units


def make_get_inverse_throughput(inverse_throughput: Mapping[Any, Any]) -> Callable[[Any], int]:
    """Create a `get_inverse_throughput` function compatible with SLOTHY."""

    def get_inverse_throughput(src):
        instclass_src = find_class(src)
        return lookup_multidict(inverse_throughput, src, instclass_src)

    return get_inverse_throughput
