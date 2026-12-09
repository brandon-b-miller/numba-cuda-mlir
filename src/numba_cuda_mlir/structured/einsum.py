# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Einsum subscripts, which are already the description a contraction needs.

``"ij,jk->ik"`` says everything the compiler has to know about a matmul's
iteration space, and it says it in notation an array programmer learned from
NumPy rather than from a compiler. Each operand's subscript list is an access
map; an index that reaches the output is iterated in parallel, and one that
does not is reduced. Both facts fall out of the string mechanically, so a
library never writes an affine map.
"""

from numba_cuda_mlir._mlir import ir

PARALLEL = "parallel"
REDUCTION = "reduction"


class SubscriptError(ValueError):
    """Subscripts that do not describe an iteration space."""


def parse(subscripts: str):
    """Split ``"ij,jk->ik"`` into operand index lists and the result's.

    The explicit arrow is required. Implicit-output einsum infers the result
    from alphabetical order of the indices appearing once, which is a
    convenience when writing a one-off call and a trap when declaring an
    operation's contract.
    """
    if "->" not in subscripts:
        raise SubscriptError(
            f"{subscripts!r} has no '->'; write the output indices explicitly so the "
            "operation's result shape is stated rather than inferred"
        )
    inputs, output = subscripts.split("->")
    operands = [term.strip() for term in inputs.split(",")]
    output = output.strip()
    if not all(operands):
        raise SubscriptError(f"{subscripts!r} has an empty operand term")
    for term in (*operands, output):
        if len(set(term)) != len(term):
            raise SubscriptError(
                f"{subscripts!r} repeats an index within one term; a diagonal is not a "
                "contraction and has to be lowered directly"
            )
    seen = set().union(*(set(term) for term in operands))
    if not set(output) <= seen:
        missing = "".join(sorted(set(output) - seen))
        raise SubscriptError(f"{subscripts!r} names {missing!r} in the result but in no operand")
    return operands, output


def iteration_space(subscripts: str):
    """The loop index order and each index's iterator kind.

    Parallel indices come first and in the order the result names them, so
    the generated loop nest is already in the order a reader of the subscripts
    would expect.
    """
    operands, output = parse(subscripts)
    reduced = sorted(set().union(*(set(term) for term in operands)) - set(output))
    order = list(output) + reduced
    kinds = [PARALLEL] * len(output) + [REDUCTION] * len(reduced)
    return order, kinds


def indexing_maps(subscripts: str):
    """One affine map per operand, then one for the result."""
    operands, output = parse(subscripts)
    order, _ = iteration_space(subscripts)
    position = {index: slot for slot, index in enumerate(order)}
    return [
        ir.AffineMap.get(len(order), 0, [ir.AffineDimExpr.get(position[index]) for index in term])
        for term in (*operands, output)
    ]


def iterator_types(subscripts: str):
    """The iterator attribute array for the whole loop nest."""
    _, kinds = iteration_space(subscripts)
    return ir.ArrayAttr.get(
        [ir.Attribute.parse(f"#linalg.iterator_type<{kind}>") for kind in kinds]
    )


def is_reduction(subscripts: str) -> bool:
    """Whether anything is folded, i.e. whether an identity is needed."""
    return REDUCTION in iteration_space(subscripts)[1]
