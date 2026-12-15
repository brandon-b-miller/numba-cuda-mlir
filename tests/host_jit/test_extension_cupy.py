# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worked CuPy example for the minimal ``host_jit`` extension API.

Read the CuPy registration block below as the PR a CuPy maintainer would
review: zero MLIR imports, zero Numba-internal imports, no ``AffineMap`` /
``RankedTensorType`` / ``InsertionPoint`` / ``YieldOp`` boilerplate.  Every
line states a CuPy semantic fact and nothing else.
"""

from __future__ import annotations

import operator

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from numba_cuda_mlir.experimental.host import (
    Static,
    Tensor,
    elementwise,
    host_attr,
    host_jit,
    host_method,
    host_op,
    host_type,
    reduce,
    static_attr,
)
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


# ---------------------------------------------------------------------------
# CuPy host extension — what a CuPy PR actually contains
# ---------------------------------------------------------------------------


@host_type(cp.ndarray)
class CuPyArray:
    dtype: np.dtype
    ndim: int

    @classmethod
    def from_object(cls, arr: cp.ndarray):
        return cls(dtype=arr.dtype, ndim=arr.ndim)

    def mlir_type(self):
        return Tensor(self.dtype, self.ndim)


def _same_float_array(lhs: CuPyArray, rhs: CuPyArray):
    if lhs == rhs and lhs.dtype.kind == "f":
        return lhs
    return None


@host_op(cp.multiply, operator.mul)
class Multiply:
    infer = _same_float_array
    lower = elementwise(lambda a, b: a * b)


@host_op(cp.add, operator.add)
class Add:
    infer = _same_float_array
    lower = elementwise(lambda a, b: a + b)


@host_op(cp.sum)
@host_method(CuPyArray, "sum")
class Sum:
    def infer(a: CuPyArray, axis: Static[int] | None = None):
        if a.dtype.kind != "f":
            return None
        if axis is None:
            return a.dtype
        if not -a.ndim <= axis < a.ndim:
            return None
        return CuPyArray(a.dtype, a.ndim - 1) if a.ndim > 1 else a.dtype

    lower = reduce(
        lambda acc, x: acc + x,
        identity=0,
        empty="identity",
        associative=True,
        commutative=True,
    )


@host_attr(CuPyArray, "ndim")
class Ndim:
    def infer(a: CuPyArray):
        return int

    lower = static_attr(lambda a: a.ndim)


# ---------------------------------------------------------------------------
# Worked examples & invariants
# ---------------------------------------------------------------------------


def _verify_mlir(mlir_text: str) -> None:
    from numba_cuda_mlir._mlir import ir

    with ir.Context():
        module = ir.Module.parse(mlir_text)
        assert module.operation.verify()


def test_cupy_dot_sum_lowers_to_valid_linalg_mlir():
    @host_jit
    def dot_sum(a, b):
        c = cp.multiply(a, b)
        return cp.sum(c)

    a = cp.ones(256, dtype=cp.float32)
    b = cp.ones(256, dtype=cp.float32)
    result = dot_sum.compile((CuPyArray.from_object(a), CuPyArray.from_object(b)))

    _verify_mlir(result.mlir)
    assert "(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> f32" in result.mlir
    assert 'iterator_types = ["parallel"]' in result.mlir
    assert "arith.mulf" in result.mlir
    assert 'iterator_types = ["reduction"]' in result.mlir
    assert "arith.addf" in result.mlir
    assert "tensor.extract" in result.mlir
    assert result.entry_point is None
    assert result.llvm_mlir is None


def test_cupy_methods_operators_static_axis_and_multi_return():
    @host_jit
    def row_moments(a):
        return a.sum(1), (a * a).sum(1)

    mat = cp.ones((64, 128), dtype=cp.float32)
    result = row_moments.compile((CuPyArray.from_object(mat),))

    _verify_mlir(result.mlir)
    assert "(%arg0: tensor<?x?xf32>) -> (tensor<?xf32>, tensor<?xf32>)" in result.mlir
    assert "affine_map<(d0, d1) -> (d0)>" in result.mlir
    assert 'iterator_types = ["parallel", "reduction"]' in result.mlir
    assert result.mlir.count("linalg.generic") == 3
    assert "arith.mulf" in result.mlir
    assert "arith.addf" in result.mlir


def test_keyword_static_axis_negative_axis_and_scalar_composition():
    @host_jit
    def shifted_row_sum(a):
        return cp.sum(a, axis=1)

    @host_jit
    def last_axis_sum(a):
        return a.sum(-1)

    @host_jit
    def scaled_total(a):
        return cp.sum(a) + 1.0

    mat = cp.ones((8, 16), dtype=cp.float32)
    r1 = shifted_row_sum.compile((CuPyArray.from_object(mat),))
    _verify_mlir(r1.mlir)
    assert "(%arg0: tensor<?x?xf32>) -> tensor<?xf32>" in r1.mlir
    assert 'iterator_types = ["parallel", "reduction"]' in r1.mlir

    r_neg = last_axis_sum.compile((CuPyArray.from_object(mat),))
    _verify_mlir(r_neg.mlir)
    assert "(%arg0: tensor<?x?xf32>) -> tensor<?xf32>" in r_neg.mlir
    assert 'iterator_types = ["parallel", "reduction"]' in r_neg.mlir

    vec = cp.ones(16, dtype=cp.float32)
    r2 = scaled_total.compile((CuPyArray.from_object(vec),))
    _verify_mlir(r2.mlir)
    assert "arith.constant 1.000000e+00 : f64" in r2.mlir


def test_host_attr_and_live_object_compile_only_behavior():
    @host_jit
    def rank_plus_one(a):
        return a.ndim + 1

    mat = cp.ones((4, 4), dtype=cp.float32)
    with pytest.raises(TypeError, match="inspect_mlir"):
        rank_plus_one(mat)

    # Calling with a live cupy.ndarray still specialized and populated inspect_mlir().
    mlir_by_sig = rank_plus_one.inspect_mlir()
    assert len(mlir_by_sig) == 1
    mlir_text = next(iter(mlir_by_sig.values()))
    _verify_mlir(mlir_text)
    assert "arith.constant 2 : i64" in mlir_text


def test_raw_mlir_escape_hatch_uses_the_same_slot():
    from numba_cuda_mlir._mlir import ir
    from numba_cuda_mlir._mlir.dialects import arith, tensor

    def first_dim(a):
        raise NotImplementedError("host_jit only")

    @host_op(first_dim)
    class FirstDim:
        def infer(a: CuPyArray):
            return int

        def lower(a: ir.Value, *, result_type: ir.Type) -> ir.Value:
            dim = tensor.dim(a, arith.constant(ir.IndexType.get(), 0))
            return arith.index_cast(result_type, dim)

    @host_jit
    def leading_extent(a):
        return first_dim(a)

    vec = cp.ones(32, dtype=cp.float32)
    res = leading_extent.compile((CuPyArray.from_object(vec),))
    _verify_mlir(res.mlir)
    assert "tensor.dim" in res.mlir
    assert "arith.index_cast" in res.mlir


def test_host_type_does_not_clobber_global_cuda_typeof():
    from numba_cuda_mlir import types
    from numba_cuda_mlir.numba_cuda.typing.typeof import Purpose, typeof

    # Ensure cupy_types is loaded as @cuda.jit does, and confirm global typeof
    # still types cupy.ndarray as a CUDA types.Array rather than CuPyArray.
    import numba_cuda_mlir.type_defs.cupy_types  # noqa: F401

    arr = cp.ones(8, dtype=cp.float32)
    assert isinstance(typeof(arr, Purpose.argument), types.Array)


def test_runtime_axis_and_unregistered_ops_are_rejected():
    @host_jit
    def dynamic_axis(a, axis):
        return cp.sum(a, axis)

    mat = cp.ones((4, 4), dtype=cp.float32)
    with pytest.raises(TypingError):
        dynamic_axis(mat, 1)

    @host_jit
    def unregistered_op(a):
        return cp.sin(a)

    mat_ty = CuPyArray.from_object(mat)
    with pytest.raises(TypingError):
        unregistered_op.compile((mat_ty,))
