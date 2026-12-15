# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declarative MLIR builders for ``host_jit`` extensions.

These builders own the ``linalg``/``tensor`` mechanics once inside
``numba-cuda-mlir`` so external libraries can describe *what* their types and
operations mean without authoring MLIR or importing compiler internals.  Raw
``ir.Type`` / ``lower(..., *, result_type) -> ir.Value`` callbacks remain
supported in the exact same slots as an escape hatch.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, linalg, tensor
from numba_cuda_mlir.lowering_utilities.type_conversions import to_mlir_type

# Importing the dialect extensions installs ScalarValue operator overloads
# (+, -, *, /, etc.) on MLIR scalar block arguments used inside combiners.
import numba_cuda_mlir.mlir.dialect_exts.arith  # noqa: F401


@dataclass(frozen=True)
class Tensor:
    """Ranked dense tensor representation with runtime (dynamic) extents."""

    dtype: Any
    ndim: int

    def to_mlir(self) -> ir.Type:
        dyn = ir.ShapedType.get_dynamic_size()
        return ir.RankedTensorType.get([dyn] * self.ndim, to_mlir_type(self.dtype))


@dataclass(frozen=True)
class ReductionContract:
    """Algebraic properties declared on a reduction for downstream passes."""

    identity: Any = None
    empty: str = "error"
    associative: bool = False
    commutative: bool = False
    nan: str | None = None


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


def _scalar_constant(element_type: ir.Type, value: Any) -> ir.Value:
    if isinstance(element_type, ir.FloatType):
        return arith.ConstantOp(element_type, ir.FloatAttr.get(element_type, float(value))).result
    if isinstance(element_type, ir.IntegerType):
        return arith.ConstantOp(element_type, ir.IntegerAttr.get(element_type, int(value))).result
    raise TypeError(f"cannot construct a scalar constant of MLIR type {element_type}")


def elementwise(combine: Callable[..., Any]):
    """Build a ``lower`` callable for an elementwise operation over tensors.

    ``combine`` is a plain Python function over single scalar elements, e.g.
    ``lambda a, b: a * b``.
    """
    arity = len(inspect.signature(combine).parameters)

    def lower(*operands: ir.Value, result_type: ir.Type) -> ir.Value:
        if len(operands) != arity:
            raise TypeError(f"elementwise combiner expects {arity} operands, got {len(operands)}")
        out_type = ir.RankedTensorType(result_type)
        rank = out_type.rank
        elem = out_type.element_type
        identity = ir.AffineMap.get_identity(rank)
        init = tensor.empty(_dynamic_extents(operands[0]), elem)
        op = linalg.GenericOp(
            [result_type],
            list(operands),
            [init],
            _maps(*([identity] * (len(operands) + 1))),
            _iterators(*(["parallel"] * rank)),
        )
        arg_types = [ir.RankedTensorType(v.type).element_type for v in operands] + [elem]
        block = op.regions[0].blocks.append(*arg_types)
        with ir.InsertionPoint(block):
            linalg.YieldOp([combine(*block.arguments[:arity])])
        return op.results[0]

    return lower


def reduce(
    combine: Callable[[Any, Any], Any],
    *,
    identity: Any = None,
    empty: str = "error",
    associative: bool = False,
    commutative: bool = False,
    nan: str | None = None,
):
    """Build a ``lower`` callable for a reduction (fold) over a tensor.

    ``combine`` takes ``(accumulator, element)`` and returns the updated
    accumulator, e.g. ``lambda acc, x: acc + x``.  Supports full reductions
    (``axis=None``) as well as reducing one or more static axes.
    """
    if identity is None:
        raise ValueError("reduce() currently requires an identity value to seed the accumulator")
    if empty not in ("error", "identity"):
        raise ValueError(f"empty must be 'error' or 'identity', got {empty!r}")
    if nan not in (None, "propagate", "quiet"):
        raise ValueError(f"nan must be None, 'propagate', or 'quiet', got {nan!r}")

    contract = ReductionContract(
        identity=identity,
        empty=empty,
        associative=associative,
        commutative=commutative,
        nan=nan,
    )

    def lower(
        operand: ir.Value,
        axis: int | tuple[int, ...] | None = None,
        *,
        result_type: ir.Type,
    ) -> ir.Value:
        in_type = ir.RankedTensorType(operand.type)
        rank = in_type.rank
        elem = in_type.element_type
        seed_val = identity(elem) if callable(identity) else identity
        seed_cst = _scalar_constant(elem, seed_val)

        if axis is None:
            reduced = set(range(rank))
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            reduced = {a + rank if a < 0 else a for a in axes}

        kept = [d for d in range(rank) if d not in reduced]
        out_dims = [ir.AffineDimExpr.get(d) for d in kept]
        out_tensor = ir.RankedTensorType.get([ir.ShapedType.get_dynamic_size()] * len(kept), elem)
        init_empty = tensor.empty(_dynamic_extents(operand, axes=kept), elem)
        seed = linalg.fill(seed_cst, outs=[init_empty])
        iters = ["reduction" if d in reduced else "parallel" for d in range(rank)]

        op = linalg.GenericOp(
            [out_tensor],
            [operand],
            [seed],
            _maps(ir.AffineMap.get_identity(rank), ir.AffineMap.get(rank, 0, out_dims)),
            _iterators(*iters),
        )
        block = op.regions[0].blocks.append(elem, elem)
        with ir.InsertionPoint(block):
            # linalg.generic block args are (input_element, output_accumulator).
            linalg.YieldOp([combine(block.arguments[1], block.arguments[0])])
        return op.results[0] if kept else tensor.extract(op.results[0], [])

    lower.contract = contract
    return lower


class _StaticAttrBuilder:
    """Marker wrapper produced by :func:`static_attr`."""

    def __init__(self, getter: Callable[[Any], Any]):
        self.getter = getter

    def lower_type(self, host_type_instance: Any, result_type: ir.Type) -> ir.Value:
        return _scalar_constant(result_type, self.getter(host_type_instance))


def static_attr(getter: Callable[[Any], Any]) -> _StaticAttrBuilder:
    """Build a ``lower`` entry for an attribute known from the type's static fields."""
    return _StaticAttrBuilder(getter)
