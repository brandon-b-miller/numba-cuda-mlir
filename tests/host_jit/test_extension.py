# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A library plugging its own type and operations into host_jit.

The type here is deliberately not built on an existing Numba type. Reusing
one would bring its built-in templates along, and the test would then pass
without exercising anything this API supplies. ``Column`` starts with
nothing, so every part of it had to be registered.
"""

import pytest

from numba_cuda_mlir import extending, types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, linalg, tensor
from numba_cuda_mlir.experimental.host import host_jit, register_host_type
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


class ColumnType(types.Type):
    def __init__(self, dtype):
        self.dtype = dtype
        super().__init__(name=f"Column({dtype})")

    @property
    def key(self):
        return self.dtype


@register_model(ColumnType)
class ColumnModel(PrimitiveModel):
    def __init__(self, dmm, fe_type):
        from numba_cuda_mlir.lowering_utilities.type_conversions import to_mlir_type

        element = to_mlir_type(fe_type.dtype)
        shape = [ir.ShapedType.get_dynamic_size()]
        super().__init__(dmm, fe_type, ir.RankedTensorType.get(shape, element))


register_host_type("Column", lambda typ: isinstance(typ, ColumnType))


def column_sum(column):
    raise NotImplementedError("only callable inside a compiled function")


@extending.type_callable(column_sum)
def _type_column_sum(context):
    def typer(column):
        if isinstance(column, ColumnType):
            return column.dtype

    return typer


@extending.lowering_registry.lower(column_sum, ColumnType)
def _lower_column_sum(builder, target, args, kwargs):
    operand = builder.load_var(args[0])
    element_type = operand.type.element_type
    seed = linalg.fill(arith.constant(element_type, 0.0), outs=[tensor.empty([], element_type)])
    op = linalg.GenericOp(
        [ir.RankedTensorType.get([], element_type)],
        [operand],
        [seed],
        ir.ArrayAttr.get(
            [
                ir.AffineMapAttr.get(ir.AffineMap.get_identity(1)),
                ir.AffineMapAttr.get(ir.AffineMap.get(1, 0, [])),
            ]
        ),
        ir.ArrayAttr.get([ir.Attribute.parse("#linalg.iterator_type<reduction>")]),
    )
    block = op.regions[0].blocks.append(element_type, element_type)
    with ir.InsertionPoint(block):
        linalg.YieldOp([arith.addf(block.arguments[0], block.arguments[1])])
    builder.store_var(target, tensor.extract(op.results[0], []))


extending.refresh_registries()

float64_column = ColumnType(types.float64)


@pytest.fixture(scope="module")
def compiled():
    @host_jit
    def total(column):
        return column_sum(column) + 1.0

    return total.compile((float64_column,))


def test_registered_type_reaches_the_function_signature(compiled):
    assert "tensor<?xf64>" in compiled.mlir
    assert compiled.signature.return_type == types.float64


def test_registered_lowering_emits_its_own_dialect_ops(compiled):
    assert "linalg.generic" in compiled.mlir
    assert 'iterator_types = ["reduction"]' in compiled.mlir
    assert "arith.addf" in compiled.mlir


def test_scalar_work_around_the_library_op_still_lowers(compiled):
    # The trailing + 1.0 is host_jit's own scalar path, not the extension's.
    assert "arith.constant 1.000000e+00 : f64" in compiled.mlir


def test_type_without_a_native_representation_is_not_callable():
    @host_jit
    def total(column):
        return column_sum(column)

    result = total.compile((float64_column,))
    assert result.entry_point is None
    assert result.llvm_mlir is None


def test_unregistered_type_is_rejected():
    class Unregistered(types.Type):
        def __init__(self):
            super().__init__(name="Unregistered")

    @host_jit
    def identity(value):
        return value

    with pytest.raises(TypingError, match="does not support an argument"):
        identity.compile((Unregistered(),))


def test_unregistered_call_is_still_rejected():
    def not_registered(column):
        raise NotImplementedError

    @host_jit
    def use(column):
        return not_registered(column)

    with pytest.raises(TypingError):
        use.compile((float64_column,))
