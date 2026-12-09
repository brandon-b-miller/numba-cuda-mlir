# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A library declaring its operations instead of lowering them.

``Column`` is deliberately not built on ``types.Array``. An array type would
arrive carrying Numba's built-in templates and the tests would then pass
without saying anything about what the structured API supplies. The point
being tested is that the drivers work for a type that is not an array and
never mention one.
"""

import pytest

from numba_cuda_mlir import extending, structured, types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir.experimental.host import host_jit, register_host_type
from numba_cuda_mlir.lowering_utilities.type_conversions import to_mlir_type
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.structured import einsum
from numba_cuda_mlir.structured.contract import Contract, ContractError


class Column(types.Type):
    def __init__(self, dtype):
        self.dtype = dtype
        super().__init__(name=f"Column({dtype})")

    @property
    def key(self):
        return self.dtype


@register_model(Column)
class ColumnModel(PrimitiveModel):
    def __init__(self, dmm, fe_type):
        shape = [ir.ShapedType.get_dynamic_size()]
        super().__init__(dmm, fe_type, ir.RankedTensorType.get(shape, to_mlir_type(fe_type.dtype)))


register_host_type("Column", lambda typ: isinstance(typ, Column))


def column_multiply(lhs, rhs):
    raise NotImplementedError("only callable inside a compiled function")


def column_sum(column):
    raise NotImplementedError("only callable inside a compiled function")


def column_min(column):
    raise NotImplementedError("only callable inside a compiled function")


def _same(lhs, rhs):
    if isinstance(lhs, Column) and lhs.key == getattr(rhs, "key", None):
        return lhs


def _element(column):
    if isinstance(column, Column):
        return column.dtype


structured.elementwise(column_multiply, on=Column, combine=lambda x, y: x * y, returns=_same)
structured.fold(
    column_sum,
    on=Column,
    combine=lambda a, b: a + b,
    returns=_element,
    identity=lambda element: 0,
    empty="identity",
    associative=True,
    commutative=True,
)
structured.fold(
    column_min,
    on=Column,
    combine=structured.minimum,
    returns=_element,
    identity=lambda element: float("inf"),
    empty="error",
    associative=True,
    commutative=True,
    nan="propagate",
)

extending.refresh_registries()

float64_column = Column(types.float64)


@pytest.fixture(scope="module")
def compiled():
    @host_jit
    def statistics(column):
        squared = column_multiply(column, column)
        return column_sum(squared) + column_min(column)

    return statistics.compile((float64_column,))


# --------------------------------------------------------------------------
# What the declarations produce
# --------------------------------------------------------------------------


def test_declared_type_reaches_the_signature(compiled):
    assert "tensor<?xf64>" in compiled.mlir
    assert compiled.signature.return_type == types.float64


def test_elementwise_becomes_a_parallel_generic(compiled):
    assert 'iterator_types = ["parallel"]' in compiled.mlir
    assert "arith.mulf" in compiled.mlir


def test_fold_becomes_a_reduction_generic(compiled):
    assert 'iterator_types = ["reduction"]' in compiled.mlir
    assert "arith.addf" in compiled.mlir


def test_identity_is_typed_as_the_element_not_as_python(compiled):
    # identity=lambda element: 0 is a Python int; an integer attribute wearing
    # a float type prints as something MLIR cannot read back.
    assert "arith.constant 0.000000e+00 : f64" in compiled.mlir
    assert ir.Module.parse is not None
    assert "linalg.fill" in compiled.mlir


def test_nan_policy_selects_the_propagating_instruction(compiled):
    assert "arith.minimumf" in compiled.mlir
    assert "arith.minnumf" not in compiled.mlir


def test_emitted_module_round_trips(compiled):
    from numba_cuda_mlir.lowering_utilities import context as mlir_context

    with mlir_context.get_context(), ir.Location.unknown():
        module = ir.Module.parse(compiled.mlir)
        module.operation.verify()


# --------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------


def test_declarations_are_queryable_by_callable():
    declared = structured.lookup(column_sum)
    assert declared.kind == "fold"
    assert declared.contract.associative is True
    assert declared.contract.empty == "identity"


def test_a_property_left_unstated_licenses_nothing():
    declared = structured.lookup(column_multiply)
    assert declared.contract.associative is False
    assert declared.contract.promote is None
    assert declared.contract.nan is None


def test_theorems_attach_to_an_existing_declaration():
    structured.theorem(column_min, observed_as="rank_only")
    assert structured.lookup(column_min).theorems == ({"observed_as": "rank_only"},)


def test_a_theorem_needs_something_to_attach_to():
    def undeclared():
        pass

    with pytest.raises(ContractError, match="no declaration"):
        structured.theorem(undeclared, monotone_in="x")


# --------------------------------------------------------------------------
# The contract refuses what it cannot act on
# --------------------------------------------------------------------------


def test_an_unimplemented_policy_is_refused_at_declaration():
    with pytest.raises(ContractError, match="not a policy this release implements"):
        Contract(promote="jax")


def test_empty_identity_without_an_identity_is_refused():
    with pytest.raises(ContractError, match="no identity was given"):
        Contract(empty="identity")


def test_identity_and_empty_are_separate_facts():
    # A float minimum has a usable seed and still rejects an empty input.
    contract = Contract(identity=lambda element: float("inf"), empty="error")
    assert contract.identity is not None
    assert contract.empty == "error"


def test_promote_numpy_is_opt_in():
    assert Contract().result_dtype(types.float32, types.float32) == types.float32
    with pytest.raises(ContractError, match="no promote policy"):
        Contract().result_dtype(types.float32, types.float64)
    assert Contract(promote="numpy").result_dtype(types.float32, types.float64) == (types.float64)


def test_widen_follows_numpys_reduce_rule():
    assert Contract(accumulate="widen").accumulator_dtype(types.int8) == types.int64
    assert Contract(accumulate="widen").accumulator_dtype(types.float32) == types.float32
    assert Contract().accumulator_dtype(types.int8) == types.int8


def test_a_fold_without_a_seed_says_so():
    def unseeded(column):
        raise NotImplementedError

    structured.fold(
        unseeded, on=Column, combine=lambda a, b: a + b, returns=_element, identity=None
    )
    extending.refresh_registries()

    @host_jit
    def use(column):
        return unseeded(column)

    with pytest.raises(ContractError, match="no value to start an accumulator"):
        use.compile((float64_column,))


# --------------------------------------------------------------------------
# Einsum subscripts are the contraction's description
# --------------------------------------------------------------------------


def test_output_indices_decide_which_loops_are_reductions():
    order, kinds = einsum.iteration_space("ij,jk->ik")
    assert order == ["i", "k", "j"]
    assert kinds == ["parallel", "parallel", "reduction"]


def test_an_elementwise_subscript_reduces_nothing():
    assert einsum.is_reduction("i,i->i") is False
    assert einsum.is_reduction("i,i->") is True


def test_one_indexing_map_per_operand_and_one_for_the_result():
    from numba_cuda_mlir.lowering_utilities import context as mlir_context

    with mlir_context.get_context(), ir.Location.unknown():
        maps = einsum.indexing_maps("ij,jk->ik")
    assert len(maps) == 3
    # Loop order is i, k, j: the result's indices first, then what is reduced.
    assert [str(each) for each in maps] == [
        "(d0, d1, d2) -> (d0, d2)",
        "(d0, d1, d2) -> (d2, d1)",
        "(d0, d1, d2) -> (d0, d1)",
    ]


def test_an_implicit_output_is_refused():
    with pytest.raises(einsum.SubscriptError, match="no '->'"):
        einsum.parse("ij,jk")


def test_an_index_named_only_in_the_result_is_refused():
    with pytest.raises(einsum.SubscriptError, match="in no operand"):
        einsum.parse("ij->ik")
