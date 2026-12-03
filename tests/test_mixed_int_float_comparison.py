# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests comparing a float against an integer in a kernel.

Arithmetic between a float and an integer asks Numba which promotion it
resolved; comparison does not, and falls back to a helper that works only from
MLIR values. By then the Numba types are gone, so the helper declares every
integer wider than one bit to be signed and promotes on MLIR widths.

Two defects come out of that one helper. An unsigned operand with its top bit
set is read as negative, and the common type is chosen as the wider of the two
*widths* rather than the type NumPy and Numba resolve -- float32 against int32
is compared in float32 where both say float64.

Arithmetic on the same operands is correct, which is what isolates this to the
comparison path.
"""

import operator

import numpy as np
import pytest

from numba_cuda_mlir import cuda

UNSIGNED = [np.uint8, np.uint16, np.uint32, np.uint64]
ORDERING = [
    pytest.param(operator.lt, id="lt"),
    pytest.param(operator.gt, id="gt"),
    pytest.param(operator.le, id="le"),
    pytest.param(operator.ge, id="ge"),
]
EQUALITY = [pytest.param(operator.eq, id="eq"), pytest.param(operator.ne, id="ne")]


def top_bit(dtype):
    """The smallest value of `dtype` whose sign bit is set."""
    return np.dtype(dtype).type(np.iinfo(dtype).max // 2 + 1)


@pytest.fixture
def compare():
    def _compare(pyop, lhs, lhs_dtype, rhs, rhs_dtype):
        @cuda.jit
        def kernel(out, x, y):
            out[0] = pyop(x[0], y[0])

        out = cuda.device_array(1, dtype=np.bool_)
        kernel[1, 1](
            out,
            cuda.to_device(np.array([lhs], dtype=lhs_dtype)),
            cuda.to_device(np.array([rhs], dtype=rhs_dtype)),
        )
        return bool(out.copy_to_host()[0])

    return _compare


@pytest.mark.parametrize("pyop", ORDERING)
@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
@pytest.mark.parametrize("float_dtype", [np.float32, np.float64], ids=["f32", "f64"])
def test_float_against_unsigned_above_the_sign_boundary(pyop, dtype, float_dtype, compare):
    value = top_bit(dtype)
    got = compare(pyop, 1.0, float_dtype, value, dtype)
    expected = bool(pyop(1.0, float(value)))
    assert got == expected, f"1.0 {pyop.__name__} {np.dtype(dtype).name}({value})"


@pytest.mark.parametrize("pyop", ORDERING)
@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_unsigned_above_the_sign_boundary_against_float(pyop, dtype, compare):
    """The operands the other way round: the defect is in both orders."""
    value = top_bit(dtype)
    got = compare(pyop, value, dtype, 1.0, np.float32)
    expected = bool(pyop(float(value), 1.0))
    assert got == expected, f"{np.dtype(dtype).name}({value}) {pyop.__name__} 1.0"


# The report's witness is an ordering predicate, so it does not show that
# equality is wrong too: a float64 of -2147483648.0 compares equal to a uint32
# of 2**31 once that operand is read as signed.
@pytest.mark.parametrize("pyop", EQUALITY)
def test_equality_against_unsigned_above_the_sign_boundary(pyop, compare):
    got = compare(pyop, -2147483648.0, np.float64, 2**31, np.uint32)
    expected = bool(pyop(-2147483648.0, float(2**31)))
    assert got == expected, f"-2147483648.0 {pyop.__name__} uint32(2**31)"


# The promotion width is wrong independently of signedness. float32 cannot
# represent 16777217, and int32 does not convert to float32 safely, so Numba
# and NumPy both resolve this comparison in float64.
@pytest.mark.parametrize("pyop,expected", [(operator.lt, True), (operator.eq, False)],
                         ids=["lt", "eq"])
def test_signed_comparison_uses_the_resolved_width(pyop, expected, compare):
    got = compare(pyop, 16777216.0, np.float32, 16777217, np.int32)
    assert got == expected, (
        f"float32(16777216.0) {pyop.__name__} int32(16777217): expected {expected}, got {got}"
    )


# Controls. Below the sign boundary the signed and unsigned readings agree, and
# arithmetic already asks Numba for the promotion, so these pass either way.
@pytest.mark.parametrize("pyop", ORDERING + EQUALITY)
@pytest.mark.parametrize("dtype", UNSIGNED + [np.int8, np.int32, np.int64],
                         ids=lambda d: np.dtype(d).name)
def test_below_the_sign_boundary_is_unchanged(pyop, dtype, compare):
    got = compare(pyop, 2.0, np.float64, 3, dtype)
    assert got == bool(pyop(2.0, 3.0))


@pytest.mark.parametrize("dtype", [np.int8, np.int32, np.int64], ids=lambda d: np.dtype(d).name)
def test_negative_signed_comparison_is_unchanged(compare, dtype):
    assert compare(operator.lt, -1.0, np.float64, -3, dtype) is False
    assert compare(operator.gt, -1.0, np.float64, -3, dtype) is True


@pytest.mark.parametrize("dtype", UNSIGNED, ids=lambda d: np.dtype(d).name)
def test_arithmetic_on_the_same_operands_is_unchanged(dtype):
    """Isolates the defect to comparison: + already resolves the promotion."""

    @cuda.jit
    def kernel(out, x, y):
        out[0] = x[0] + y[0]

    value = top_bit(dtype)
    out = cuda.device_array(1, dtype=np.float64)
    kernel[1, 1](
        out,
        cuda.to_device(np.array([1.0], dtype=np.float32)),
        cuda.to_device(np.array([value], dtype=dtype)),
    )
    assert out.copy_to_host()[0] == pytest.approx(1.0 + float(value))


@pytest.mark.parametrize("pyop", ORDERING + EQUALITY)
def test_float_against_float_is_unchanged(pyop, compare):
    assert compare(pyop, 1.5, np.float32, 2.5, np.float64) == bool(pyop(1.5, 2.5))


@pytest.mark.parametrize("pyop", ORDERING + EQUALITY)
def test_integer_against_integer_is_unchanged(pyop, compare):
    assert compare(pyop, 2, np.int32, 3, np.int64) == bool(pyop(2, 3))


@pytest.mark.parametrize("pyop", ORDERING + EQUALITY)
def test_boolean_against_integer_is_unchanged(pyop, compare):
    assert compare(pyop, True, np.bool_, 3, np.int32) == bool(pyop(1, 3))
