# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Worked CuPy example for the minimal ``host_jit`` extension API.

Notice what this file does *not* import: no ``types.Type`` subclassing, no
``DataModelManager`` / ``PrimitiveModel``, no ``typeof_impl``, no
``CallableTemplate`` / ``AbstractTemplate``, no ``lowering_registry``, and no
``refresh_registries()``.  The extension answers only the four questions the
compiler cannot answer on its own:

1. ``from_object`` — what static properties to extract from a ``cupy.ndarray``.
2. ``mlir_type``   — what MLIR type carries those static properties.
3. ``infer``       — what type an operation produces.
4. ``lower``       — what MLIR ops implement it at the active insertion point.
"""

from __future__ import annotations

import operator

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, linalg, tensor
from numba_cuda_mlir.experimental.host import (
    Static,
    host_attr,
    host_jit,
    host_method,
    host_op,
    host_type,
    to_mlir_type,
)
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


# ---------------------------------------------------------------------------
# Minimal MLIR helpers for emitting linalg ops
# ---------------------------------------------------------------------------


def _maps(*affine_maps):
    return ir.ArrayAttr.get([ir.AffineMapAttr.get(m) for m in affine_maps])


def _iterators(*kinds: str):
    return ir.ArrayAttr.get([ir.Attribute.parse(f"#linalg.iterator_type<{k}>") for k in kinds])


def _dynamic_extents(value: ir.Value, axes=None):
    index = ir.IndexType.get()
    tensor_type = ir.RankedTensorType(value.type)
    axes = range(tensor_type.rank) if axes is None else axes
    return [
        tensor.dim(value, arith.constant(index, axis))
        for axis in axes
        if tensor_type.is_dynamic_dim(axis)
    ]


def _lower_binary_elementwise(lhs: ir.Value, rhs: ir.Value, result_type: ir.Type, combine):
    tensor_type = ir.RankedTensorType(result_type)
    rank = tensor_type.rank
    elem = tensor_type.element_type
    identity = ir.AffineMap.get_identity(rank)
    init = tensor.empty(_dynamic_extents(lhs), elem)
    op = linalg.GenericOp(
        [result_type],
        [lhs, rhs],
        [init],
        _maps(identity, identity, identity),
        _iterators(*(["parallel"] * rank)),
    )
    block = op.regions[0].blocks.append(elem, elem, elem)
    with ir.InsertionPoint(block):
        linalg.YieldOp([combine(block.arguments[0], block.arguments[1])])
    return op.results[0]


# ---------------------------------------------------------------------------
# CuPy host extension: the four blanks
# ---------------------------------------------------------------------------


@host_type(cp.ndarray)
class CuPyArray:
    dtype: np.dtype
    ndim: int

    @classmethod
    def from_object(cls, arr: cp.ndarray):
        return cls(dtype=arr.dtype, ndim=arr.ndim)

    def mlir_type(self) -> ir.Type:
        dyn = ir.ShapedType.get_dynamic_size()
        return ir.RankedTensorType.get([dyn] * self.ndim, to_mlir_type(self.dtype))


def _same_float_array(lhs: CuPyArray, rhs: CuPyArray):
    if lhs == rhs and lhs.dtype.kind == "f":
        return lhs
    return None


@host_op(cp.multiply, operator.mul)
class Multiply:
    def infer(lhs: CuPyArray, rhs: CuPyArray):
        return _same_float_array(lhs, rhs)

    def lower(lhs: ir.Value, rhs: ir.Value, *, result_type: ir.Type) -> ir.Value:
        return _lower_binary_elementwise(lhs, rhs, result_type, arith.mulf)


@host_op(cp.add, operator.add)
class Add:
    def infer(lhs: CuPyArray, rhs: CuPyArray):
        return _same_float_array(lhs, rhs)

    def lower(lhs: ir.Value, rhs: ir.Value, *, result_type: ir.Type) -> ir.Value:
        return _lower_binary_elementwise(lhs, rhs, result_type, arith.addf)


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

    def lower(a: ir.Value, axis: int | None = None, *, result_type: ir.Type) -> ir.Value:
        in_type = ir.RankedTensorType(a.type)
        rank = in_type.rank
        elem = in_type.element_type
        zero = arith.constant(elem, 0.0)

        if axis is None:
            seed = linalg.fill(zero, outs=[tensor.empty([], elem)])
            op = linalg.GenericOp(
                [ir.RankedTensorType.get([], elem)],
                [a],
                [seed],
                _maps(ir.AffineMap.get_identity(rank), ir.AffineMap.get(rank, 0, [])),
                _iterators(*(["reduction"] * rank)),
            )
            block = op.regions[0].blocks.append(elem, elem)
            with ir.InsertionPoint(block):
                linalg.YieldOp([arith.addf(block.arguments[0], block.arguments[1])])
            return tensor.extract(op.results[0], [])

        norm_axis = axis + rank if axis < 0 else axis
        kept = [d for d in range(rank) if d != norm_axis]
        out_dims = [ir.AffineDimExpr.get(d) for d in kept]
        out_tensor = ir.RankedTensorType.get([ir.ShapedType.get_dynamic_size()] * len(kept), elem)
        seed = linalg.fill(zero, outs=[tensor.empty(_dynamic_extents(a, axes=kept), elem)])
        iters = ["reduction" if d == norm_axis else "parallel" for d in range(rank)]
        op = linalg.GenericOp(
            [out_tensor],
            [a],
            [seed],
            _maps(ir.AffineMap.get_identity(rank), ir.AffineMap.get(rank, 0, out_dims)),
            _iterators(*iters),
        )
        block = op.regions[0].blocks.append(elem, elem)
        with ir.InsertionPoint(block):
            linalg.YieldOp([arith.addf(block.arguments[0], block.arguments[1])])
        return op.results[0] if kept else tensor.extract(op.results[0], [])


@host_attr(CuPyArray, "ndim")
class Ndim:
    def infer(a: CuPyArray):
        return int

    def lower(a: ir.Value, *, result_type: ir.Type) -> ir.Value:
        rank = ir.RankedTensorType(a.type).rank
        return arith.constant(result_type, rank)


# ---------------------------------------------------------------------------
# Worked examples & invariants
# ---------------------------------------------------------------------------


def _verify_mlir(mlir_text: str) -> None:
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


def test_keyword_static_axis_and_host_scalar_composition():
    @host_jit
    def shifted_row_sum(a):
        return cp.sum(a, axis=1)

    @host_jit
    def scaled_total(a):
        return cp.sum(a) + 1.0

    mat = cp.ones((8, 16), dtype=cp.float32)
    r1 = shifted_row_sum.compile((CuPyArray.from_object(mat),))
    _verify_mlir(r1.mlir)
    assert "(%arg0: tensor<?x?xf32>) -> tensor<?xf32>" in r1.mlir
    assert 'iterator_types = ["parallel", "reduction"]' in r1.mlir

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
