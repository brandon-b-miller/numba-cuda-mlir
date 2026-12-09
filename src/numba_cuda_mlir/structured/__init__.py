# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare a library's operations rather than lowering them one by one.

A library says what *shape* of computation each of its operations is -- an
elementwise map, a fold, a scan, a contraction -- supplies a scalar combiner
over its own element type, and states the algebraic properties that the shape
does not show. Fusion, decomposition, collective selection and code
generation follow from that.

The division of labour is fixed: this module supplies the socket, the library
supplies the answer. Nothing here knows what a dtype is, promotes one,
broadcasts, or assumes anything about empty inputs or NaN. Widely shared
answers are available as *named policies* a library opts into by name, never
as defaults.

See ``docs/source/extending/structured.rst``.
"""

from numba_cuda_mlir.structured.contract import (
    Contract,
    ContractError,
    Declaration,
    declarations,
    lookup,
)
from numba_cuda_mlir.structured.drivers import (
    contraction,
    elementwise,
    fold,
    scan,
    theorem,
)
from numba_cuda_mlir.structured.scalars import (
    maximum,
    maximum_number,
    maximum_unsigned,
    minimum,
    minimum_number,
    minimum_unsigned,
)

__all__ = [
    "Contract",
    "ContractError",
    "Declaration",
    "contraction",
    "declarations",
    "elementwise",
    "fold",
    "lookup",
    "maximum",
    "maximum_number",
    "maximum_unsigned",
    "minimum",
    "minimum_number",
    "minimum_unsigned",
    "scan",
    "theorem",
]
