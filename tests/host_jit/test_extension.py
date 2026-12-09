# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A library plugging its own type and operations into host_jit.

``Signal`` is deliberately not built on an existing Numba type. Reusing one
would bring its built-in templates along, and the tests would then pass
without exercising anything this API supplies. ``Signal`` starts with
nothing, so every part of it had to be registered.

What is tested here is admission: which types may appear in a host_jit
function, what becomes of one that has no native representation, and what is
refused. How an operation lowers belongs to the structured API and is covered
in test_structured.py; this file declares its operation through that API
rather than restating the lowering, except in the one test that covers the
registry underneath it.
"""

import pytest

from numba_cuda_mlir import extending, structured, types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, tensor
from numba_cuda_mlir.experimental.host import host_jit, register_host_type
from numba_cuda_mlir.lowering_utilities.type_conversions import to_mlir_type
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


class SignalType(types.Type):
    def __init__(self, dtype):
        self.dtype = dtype
        super().__init__(name=f"Signal({dtype})")

    @property
    def key(self):
        return self.dtype


@register_model(SignalType)
class SignalModel(PrimitiveModel):
    def __init__(self, dmm, fe_type):
        shape = [ir.ShapedType.get_dynamic_size()]
        super().__init__(dmm, fe_type, ir.RankedTensorType.get(shape, to_mlir_type(fe_type.dtype)))


# Admitted with no native representation: these functions compile and can be
# inspected, but nothing is claimed about passing one to compiled code.
register_host_type("Signal", lambda typ: isinstance(typ, SignalType))


def signal_sum(signal):
    raise NotImplementedError("only callable inside a compiled function")


def signal_length(signal):
    raise NotImplementedError("only callable inside a compiled function")


def _element(signal):
    if isinstance(signal, SignalType):
        return signal.dtype


structured.fold(
    signal_sum,
    on=SignalType,
    combine=lambda a, b: a + b,
    returns=_element,
    identity=lambda element: 0,
    empty="identity",
    associative=True,
    commutative=True,
)


# An operation no structured shape describes reaches the same registry the
# drivers register into. This is the floor the seam rests on, not the level a
# library is expected to work at.
@extending.type_callable(signal_length)
def _type_signal_length(context):
    def typer(signal):
        if isinstance(signal, SignalType):
            return types.int64

    return typer


@extending.lowering_registry.lower(signal_length, SignalType)
def _lower_signal_length(builder, target, args, kwargs):
    extent = tensor.dim(builder.load_var(args[0]), arith.constant(ir.IndexType.get(), 0))
    builder.store_var(target, arith.index_cast(ir.IntegerType.get_signless(64), extent))


extending.refresh_registries()

float64_signal = SignalType(types.float64)


@pytest.fixture(scope="module")
def compiled():
    @host_jit
    def total(signal):
        return signal_sum(signal) + 1.0

    return total.compile((float64_signal,))


def test_registered_type_reaches_the_function_signature(compiled):
    assert "tensor<?xf64>" in compiled.mlir
    assert compiled.signature.return_type == types.float64


def test_declared_operation_lowers(compiled):
    assert "linalg.generic" in compiled.mlir
    assert 'iterator_types = ["reduction"]' in compiled.mlir
    assert "arith.addf" in compiled.mlir


def test_scalar_work_around_the_library_op_still_lowers(compiled):
    # The trailing + 1.0 is host_jit's own scalar path, not the extension's.
    assert "arith.constant 1.000000e+00 : f64" in compiled.mlir


def test_type_without_a_native_representation_is_not_callable():
    @host_jit
    def total(signal):
        return signal_sum(signal)

    result = total.compile((float64_signal,))
    assert result.entry_point is None
    assert result.llvm_mlir is None


def test_raw_lowering_registry_is_still_reachable():
    @host_jit
    def length(signal):
        return signal_length(signal)

    result = length.compile((float64_signal,))
    assert "tensor.dim" in result.mlir
    assert result.signature.return_type == types.int64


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
    def not_registered(signal):
        raise NotImplementedError

    @host_jit
    def use(signal):
        return not_registered(signal)

    with pytest.raises(TypingError):
        use.compile((float64_signal,))
