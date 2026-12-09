# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The four shapes a library's operations can take, and how each is built.

There is one elementwise driver and one fold driver in the world, and before
this module every library that wanted them wrote its own. What a library
supplies instead is a scalar combiner over its own element type, which the
driver traces without inspecting -- so an element that happens to be a value
paired with a validity bit needs no special case anywhere below.

Everything is emitted as ``linalg.generic`` rather than the named forms. The
named ops read better, but the passes that have to fuse these -- elementwise
into consumer, then sibling folds into one multi-result op -- are written
against the generic form, and generalizing afterwards only discards the
structure just built.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from numba_cuda_mlir import extending, types
from numba_cuda_mlir._mlir import ir
from numba_cuda_mlir._mlir.dialects import arith, linalg, tensor
from numba_cuda_mlir.structured import einsum
from numba_cuda_mlir.structured.contract import (
    Contract,
    ContractError,
    Declaration,
    lookup,
    record,
)

__all__ = ["contraction", "elementwise", "fold", "scan", "theorem"]

_lower = extending.lowering_registry.lower


def _arity_of(combine: Callable) -> int:
    try:
        return len(inspect.signature(combine).parameters)
    except (TypeError, ValueError):
        raise ContractError(
            "the arity of combine could not be read; pass a plain function or lambda, "
            "or state arity= explicitly"
        ) from None


def _maps(*affine_maps):
    return ir.ArrayAttr.get([ir.AffineMapAttr.get(each) for each in affine_maps])


def _iterators(kind: str, count: int):
    return ir.ArrayAttr.get([ir.Attribute.parse(f"#linalg.iterator_type<{kind}>")] * count)


def _dynamic_extents(value):
    """The runtime sizes of a shaped value, for allocating one shaped like it."""
    index = ir.IndexType.get()
    return [
        tensor.dim(value, arith.constant(index, axis))
        for axis in range(value.type.rank)
        if value.type.is_dynamic_dim(axis)
    ]


def _region(op, combine, argument_types):
    """Trace `combine` into the op's body and yield what it produced."""
    block = op.regions[0].blocks.append(*argument_types)
    with ir.InsertionPoint(block):
        produced = combine(*block.arguments[: _arity_of(combine)])
        linalg.YieldOp([produced])
    return op.results[0]


def _element_of(value):
    return ir.RankedTensorType(value.type).element_type


def _constant(element_type, value):
    """A constant of exactly `element_type`, whatever Python type `value` is.

    A library writing ``identity=lambda element: 0`` means zero, not an
    integer; inferring the attribute from the Python value instead produces an
    integer constant wearing a float type, which prints as something MLIR
    cannot read back.
    """
    if isinstance(element_type, ir.FloatType):
        attribute = ir.FloatAttr.get(element_type, float(value))
    elif isinstance(element_type, ir.IntegerType):
        attribute = ir.IntegerAttr.get(element_type, int(value))
    else:
        raise ContractError(
            f"an identity of {element_type} is not a scalar this release can build; "
            "supply the operation's lowering directly"
        )
    return arith.ConstantOp(element_type, attribute).result


def _seed(builder, element_type, numba_element_type, declaration):
    """A rank-0 tensor holding the declared identity."""
    if declaration.contract.identity is None:
        raise ContractError(
            f"{declaration.callable} was declared without an identity, so there is no "
            "value to start an accumulator from. A fold with no identity can only run "
            "sequentially seeded by its first element, which this release does not "
            "emit; supply identity= if one exists for your element type"
        )
    value = declaration.contract.identity(numba_element_type)
    return linalg.fill(
        _constant(element_type, value),
        outs=[tensor.empty([], element_type)],
    )


def _register_typer(fn, returns):
    @extending.type_callable(fn)
    def typer_for(context):
        def typer(*argument_types, **keyword_types):
            return returns(*argument_types, **keyword_types)

        return typer

    return typer_for


def elementwise(fn, *, on, combine, returns, **properties):
    """Declare an operation producing one output element per input position.

    The compiler may fuse this into whatever consumes it, so an intermediate
    it produces usually never reaches memory.
    """
    contract = Contract(**properties)
    arity = _arity_of(combine)
    declaration = record(
        Declaration(
            callable=fn,
            kind="elementwise",
            arity=arity,
            on=on,
            combine=combine,
            returns=returns,
            contract=contract,
        )
    )
    _register_typer(fn, returns)

    @_lower(fn, *([on] * arity))
    def lower(builder, target, args, kwargs):
        operands = [builder.load_var(arg) for arg in args]
        result_type = builder.get_value_type(builder.get_numba_type(target.name))
        rank = ir.RankedTensorType(result_type).rank
        element = ir.RankedTensorType(result_type).element_type
        identity_map = ir.AffineMap.get_identity(rank)
        op = linalg.GenericOp(
            [result_type],
            operands,
            [tensor.empty(_dynamic_extents(operands[0]), element)],
            _maps(*([identity_map] * (len(operands) + 1))),
            _iterators("parallel", rank),
        )
        argument_types = [_element_of(each) for each in operands] + [element]
        builder.store_var(target, _region(op, combine, argument_types))

    return declaration


def fold(fn, *, on, combine, returns, identity=None, axes="all", **properties):  # noqa: PLR0913
    """Declare an operation that combines across an axis.

    This is the shape with the most algebraic structure to exploit, and so
    the one where the contract pays for itself: ``associative=True`` is what
    permits decomposing it across threads at all.
    """
    if axes != "all":
        raise ContractError(
            f"axes={axes!r} is not implemented; this release folds every axis. "
            "Register a separate operation per axis arrangement for now"
        )
    contract = Contract(identity=identity, **properties)
    declaration = record(
        Declaration(
            callable=fn,
            kind="fold",
            arity=1,
            on=on,
            combine=combine,
            returns=returns,
            contract=contract,
            axes=axes,
        )
    )
    _register_typer(fn, returns)

    @_lower(fn, on)
    def lower(builder, target, args, kwargs):
        operand = builder.load_var(args[0])
        rank = ir.RankedTensorType(operand.type).rank
        numba_result = builder.get_numba_type(target.name)
        element = builder.get_value_type(numba_result)
        scalar_tensor = ir.RankedTensorType.get([], element)
        op = linalg.GenericOp(
            [scalar_tensor],
            [operand],
            [_seed(builder, element, numba_result, declaration)],
            _maps(ir.AffineMap.get_identity(rank), ir.AffineMap.get(rank, 0, [])),
            _iterators("reduction", rank),
        )
        folded = _region(op, combine, [_element_of(operand), element])
        builder.store_var(target, tensor.extract(folded, []))

    return declaration


def scan(fn, *, on, combine, returns, identity=None, inclusive=True, **properties):
    """Declare a fold that keeps every partial result.

    Recorded but not yet lowered: linalg has no scan, and the vocabulary for
    one lives at ``vector.scan``. The declaration is accepted so a library can
    state the operation now; calling it raises.
    """
    contract = Contract(identity=identity, **properties)
    declaration = record(
        Declaration(
            callable=fn,
            kind="scan",
            arity=1,
            on=on,
            combine=combine,
            returns=returns,
            contract=contract,
            inclusive=inclusive,
        )
    )
    _register_typer(fn, returns)

    @_lower(fn, on)
    def lower(builder, target, args, kwargs):
        raise NotImplementedError(
            f"{fn} is declared as a scan, which this release records but cannot lower: "
            "linalg has no scan op. Lower it directly for now, through the low-level "
            "extension API"
        )

    return declaration


def contraction(fn, subscripts, *, on, combine, accumulate, returns, identity=None, **properties):
    """Declare an operation whose iteration space is named by einsum subscripts.

    ``combine`` produces a term from one element of each operand and
    ``accumulate`` folds those terms together, so a matmul is
    ``combine=lambda x, y: x * y`` with ``accumulate=lambda a, b: a + b``.
    """
    operand_terms, _ = einsum.parse(subscripts)
    arity = len(operand_terms)
    if _arity_of(combine) != arity:
        raise ContractError(
            f"{subscripts!r} names {arity} operands but combine takes {_arity_of(combine)}"
        )
    contract = Contract(identity=identity, **properties)
    declaration = record(
        Declaration(
            callable=fn,
            kind="contraction",
            arity=arity,
            on=on,
            combine=combine,
            returns=returns,
            contract=contract,
            subscripts=subscripts,
            accumulate_combine=accumulate,
        )
    )
    _register_typer(fn, returns)

    # The subscripts are validated now and turned into maps later: an affine
    # map needs a live MLIR context, and registration happens at import.
    reduces = einsum.is_reduction(subscripts)

    @_lower(fn, *([on] * arity))
    def lower(builder, target, args, kwargs):
        maps = einsum.indexing_maps(subscripts)
        iterators = einsum.iterator_types(subscripts)
        operands = [builder.load_var(arg) for arg in args]
        numba_result = builder.get_numba_type(target.name)
        result_type = builder.get_value_type(numba_result)
        element = ir.RankedTensorType(result_type).element_type
        if reduces:
            element_numba = getattr(numba_result, "dtype", numba_result)
            init = _seed(builder, element, element_numba, declaration)
        else:
            init = tensor.empty(_dynamic_extents(operands[0]), element)

        def body(*arguments):
            *inputs, accumulator = arguments
            term = combine(*inputs)
            return accumulate(accumulator, term) if reduces else term

        op = linalg.GenericOp(
            [result_type if not reduces else ir.RankedTensorType(init.type)],
            operands,
            [init],
            _maps(*maps),
            iterators,
        )
        argument_types = [_element_of(each) for each in operands] + [element]
        block = op.regions[0].blocks.append(*argument_types)
        with ir.InsertionPoint(block):
            linalg.YieldOp([body(*block.arguments)])
        builder.store_var(target, op.results[0])

    return declaration


def theorem(fn, **statement: Any):
    """Record a fact about `fn` that no compiler could derive from the program.

    The test is whether a perfect compiler given complete information about
    the program could reach the same conclusion. If it could, the fact is
    about the program and does not belong here; if it could not, it is about
    what the computation is *for*, its proof lives in the library author's
    head, and there has until now been nowhere to put it.

    Recorded and queryable through
    :func:`~numba_cuda_mlir.structured.contract.declarations`. No pass in this
    release consumes one; the registry exists first so that the facts can be
    collected, which is the order every comparable registry grew in.
    """
    declared = lookup(fn)
    if declared is None:
        raise ContractError(
            f"{fn} has no declaration to attach a theorem to; declare its shape first "
            "with elementwise(), fold(), scan() or contraction()"
        )
    return record(declared.with_theorem(statement))
