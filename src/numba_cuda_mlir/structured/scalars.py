# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scalar operations a combiner can be written in terms of.

Arithmetic needs nothing from here: the values a combiner receives carry
operator overloads, so ``lambda a, b: a + b`` emits an add. Minimum and
maximum do, for two reasons. Python's builtins decide between their operands
by truth value, which a value that exists only inside a compiler cannot
supply; and there are two of each, differing in what they do with NaN, so a
library has to be able to say which one it meant.
"""

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith

__all__ = [
    "maximum",
    "maximum_number",
    "maximum_unsigned",
    "minimum",
    "minimum_number",
    "minimum_unsigned",
]


def _is_float(value):
    return isinstance(value.type, ir.FloatType)


def minimum(lhs, rhs):
    """The smaller operand, propagating NaN.

    This is what ``numpy.minimum`` and ``numpy.min`` do: if either operand is
    NaN the result is NaN. Declare it with ``nan="propagate"``.
    """
    return arith.minimumf(lhs, rhs) if _is_float(lhs) else arith.minsi(lhs, rhs)


def maximum(lhs, rhs):
    """The larger operand, propagating NaN."""
    return arith.maximumf(lhs, rhs) if _is_float(lhs) else arith.maxsi(lhs, rhs)


def minimum_number(lhs, rhs):
    """The smaller operand, ignoring a NaN operand.

    This is C's ``fminf`` and IEEE's minNum. It is what most collective
    libraries implement, and it is *not* what NumPy's ``min`` means. Declare
    it with ``nan="quiet"``.
    """
    return arith.minnumf(lhs, rhs) if _is_float(lhs) else arith.minsi(lhs, rhs)


def maximum_number(lhs, rhs):
    """The larger operand, ignoring a NaN operand."""
    return arith.maxnumf(lhs, rhs) if _is_float(lhs) else arith.maxsi(lhs, rhs)


def minimum_unsigned(lhs, rhs):
    """The smaller operand, read as unsigned.

    Integers reach the compiler signless, so the other helpers here assume
    signed. A library whose integers are unsigned says so by using this.
    """
    return arith.minui(lhs, rhs)


def maximum_unsigned(lhs, rhs):
    """The larger operand, read as unsigned."""
    return arith.maxui(lhs, rhs)
