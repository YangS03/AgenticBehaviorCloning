# SPDX-License-Identifier: Apache-2.0
"""Optional FBA implementation; importing this namespace does not load engines."""

__all__ = ["SolverFBA"]


def __getattr__(name):
    if name == "SolverFBA":
        from .solver import SolverFBA
        return SolverFBA
    raise AttributeError(name)
