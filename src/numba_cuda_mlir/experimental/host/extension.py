# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seam through which a library makes its own types usable under host_jit.

host_jit shipped supporting scalars only, with the restriction spelled out at
every site that touched a type. This module is the single place that answers
"may this type appear in a host_jit function, and how does it cross the native
boundary"; scalars are registered here like any other kind, so a library's
types reach the compiler by the same route the built-in ones do.

Typing and lowering are not configured here. A library registers those with
Numba through ``numba_cuda_mlir.extending`` exactly as it would for the device
target, and host_jit dispatches to them through the shared lowering registry.
What this module adds is admission: without an entry, a type is rejected before
typing ever runs.
"""

from dataclasses import dataclass
from typing import Any, Callable

from numba_cuda_mlir.numba_cuda import types
from numba_cuda_mlir.numba_cuda.core.errors import TypingError


@dataclass(frozen=True)
class HostType:
    """One library's claim over a family of Numba types.

    ``match`` decides membership. ``ctype`` returns the ctypes object used for
    the native ABI slot, and may be None for a type that the compiler accepts
    but cannot yet pass to compiled code; such a function can be compiled and
    inspected but not called.
    """

    name: str
    match: Callable[[types.Type], bool]
    ctype: Callable[[types.Type], Any] | None = None

    @property
    def executable(self) -> bool:
        return self.ctype is not None


_registry: list[HostType] = []


def register_host_type(name, match, *, ctype=None):
    """Admit a family of Numba types to host_jit.

    Later registrations take precedence, so a library may claim a type that an
    earlier entry also matches.
    """
    entry = HostType(name=name, match=match, ctype=ctype)
    _registry.append(entry)
    return entry


def lookup(typ) -> HostType | None:
    typ = types.unliteral(typ)
    for entry in reversed(_registry):
        if entry.match(typ):
            return entry
    return None


def is_supported(typ) -> bool:
    return isinstance(typ, types.NoneType) or lookup(typ) is not None


def is_executable(typ) -> bool:
    """Whether a value of this type can cross the native call boundary."""
    if isinstance(typ, types.NoneType):
        return True
    entry = lookup(typ)
    return entry is not None and entry.executable


def check_supported(typ, what="value", error=TypingError):
    """Raise unless some registered kind admits this type.

    Callers reached from a Python call site pass ``error=TypeError``, since
    there the fault is the argument rather than the program being compiled.
    """
    if is_supported(typ):
        return typ
    known = ", ".join(sorted({entry.name for entry in _registry})) or "nothing"
    raise error(
        f"host_jit does not support {what} of type {typ}; registered host types are: {known}"
    )


def native_ctype(typ):
    """The ctypes object for this type's native ABI slot."""
    entry = lookup(types.unliteral(typ))
    if entry is None:
        check_supported(typ)
    if not entry.executable:
        raise TypeError(
            f"host_jit can compile {typ} but cannot yet pass it to compiled code; "
            f"the '{entry.name}' host type registered no native representation"
        )
    return entry.ctype(types.unliteral(typ))


def _is_host_scalar(typ):
    return (
        isinstance(typ, types.Boolean)
        or isinstance(typ, types.Integer)
        and typ.bitwidth in (8, 16, 32, 64)
        or isinstance(typ, types.Float)
        and typ.bitwidth in (32, 64)
    )


def _scalar_ctype(typ):
    from numba_cuda_mlir.numba_cuda.typing.ctypes_utils import to_ctypes

    return to_ctypes(typ)


register_host_type(
    "boolean, integer and float32/float64 scalars",
    _is_host_scalar,
    ctype=_scalar_ctype,
)
