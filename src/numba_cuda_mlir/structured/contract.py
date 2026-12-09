# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a library says about an operation, and the registry that holds it.

Every field here defaults to the reading that licenses nothing. A library that
declares an operation without saying it is associative gets a sequential fold,
not a guess; one that says nothing about NaN gets no hardware minimum. The
alternative -- defaulting to what an array library would answer -- would make
this an array library with a compiler's name on it, and the second library
through the door would find none of the guesses fit.

Shared answers are still available, but as *named policies* rather than
defaults: ``promote="numpy"`` selects a table the compiler already knows.
Choosing it is the library's statement. Having it to choose is ergonomics.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy

from numba_cuda_mlir import types
from numba_cuda_mlir.numba_cuda.np import numpy_support

#: Policies this release implements. A name outside these sets is refused at
#: registration rather than silently ignored, so a library learns at import
#: time that the answer it gave is not one the compiler can act on.
PROMOTE_POLICIES = frozenset({"numpy"})
SHAPE_POLICIES = frozenset({"same"})
ACCUMULATE_POLICIES = frozenset({"widen"})
NAN_POLICIES = frozenset({"propagate", "quiet"})
EMPTY_POLICIES = frozenset({"error", "identity"})


class ContractError(ValueError):
    """A declaration the compiler cannot act on."""


@dataclass(frozen=True)
class Contract:
    """The properties of an operation that its structure does not show.

    ``identity`` and ``empty`` are two facts that look like one and are not.
    ``identity`` is a value to start an accumulator from, which every thread
    of a decomposed fold needs; ``+inf`` serves for a floating-point minimum.
    ``empty`` is what the operation does when there is nothing to fold, which
    for that same minimum is to raise -- NumPy's "zero-size array to reduction
    operation minimum which has no identity". A seed existing does not make an
    empty input meaningful, so the default here is ``"error"`` and a library
    opts into ``"identity"`` when folding nothing really does yield the seed.
    """

    identity: Callable[[types.Type], Any] | None = None
    empty: str = "error"
    associative: bool = False
    commutative: bool = False
    accumulate: str | Callable[[types.Type], types.Type] | None = None
    nan: str | None = None
    promote: str | None = None
    shapes: str = "same"

    def __post_init__(self):
        self._check("promote", self.promote, PROMOTE_POLICIES, optional=True)
        self._check("shapes", self.shapes, SHAPE_POLICIES, optional=False)
        self._check("nan", self.nan, NAN_POLICIES, optional=True)
        self._check("empty", self.empty, EMPTY_POLICIES, optional=False)
        if isinstance(self.accumulate, str):
            self._check("accumulate", self.accumulate, ACCUMULATE_POLICIES, optional=True)
        if self.identity is not None and not callable(self.identity):
            raise ContractError(
                "identity must be a callable from the element type to a value, or None "
                "to say no value can start an accumulator for this operation"
            )
        if self.empty == "identity" and self.identity is None:
            raise ContractError(
                'empty="identity" says folding nothing yields the identity, but no '
                "identity was given"
            )

    @staticmethod
    def _check(name, value, allowed, optional):
        if value is None and optional:
            return
        if value not in allowed:
            raise ContractError(
                f"{name}={value!r} is not a policy this release implements; "
                f"choose one of {sorted(allowed)}" + (" or leave it unset" if optional else "")
            )

    def result_dtype(self, *dtypes: types.Type) -> types.Type:
        """The element type an operation produces, under the declared policy."""
        if self.promote is None:
            if len(set(dtypes)) != 1:
                raise ContractError(
                    "operands have differing element types and no promote policy was "
                    "declared; add promote= to say how your library combines them"
                )
            return dtypes[0]
        combined = numpy.result_type(*[numpy.dtype(str(dtype)) for dtype in dtypes])
        return numpy_support.from_dtype(combined)

    def accumulator_dtype(self, dtype: types.Type) -> types.Type:
        """The type a fold accumulates in, which need not be the element type."""
        if self.accumulate is None:
            return dtype
        if callable(self.accumulate):
            return self.accumulate(dtype)
        # "widen": NumPy's reduce rule. Integers narrower than the platform
        # integer accumulate in it; floats are left alone.
        if isinstance(dtype, types.Integer):
            return numpy_support.from_dtype(numpy.result_type(numpy.dtype(str(dtype)), numpy.int_))
        return dtype


@dataclass(frozen=True)
class Declaration:
    """One registered operation: its shape, its contract, and how to build it."""

    callable: Any
    kind: str
    arity: int
    on: type
    combine: Callable
    returns: Callable
    contract: Contract
    subscripts: str | None = None
    accumulate_combine: Callable | None = None
    axes: str = "all"
    inclusive: bool = True
    theorems: tuple = field(default_factory=tuple)

    def with_theorem(self, statement) -> "Declaration":
        return replace(self, theorems=self.theorems + (statement,))


_declarations: dict[Any, Declaration] = {}


def record(declaration: Declaration) -> Declaration:
    """Add a declaration to the registry, replacing any earlier one."""
    _declarations[declaration.callable] = declaration
    return declaration


def lookup(fn) -> Declaration | None:
    """The declaration for `fn`, if its library registered one."""
    return _declarations.get(fn)


def declarations() -> dict[Any, Declaration]:
    """Everything every library has declared.

    A pass wanting to exploit a property reads it from here rather than
    pattern-matching the generated region, which is the point of there being a
    registry at all: the fact is stated once and queried by name.
    """
    return dict(_declarations)
