# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal extension API for compiling external types and operations under ``host_jit``.

Getting from Python source to initial MLIR requires four answers that the
compiler cannot invent on its own:

1. Recognize a runtime object and extract its static properties (``from_object``).
2. Map those static properties to an MLIR type (``mlir_type``).
3. Infer the result type of an operation (``infer``).
4. Emit MLIR for one operation from its operand values (``lower``).

``@host_type``, ``@host_op``, ``@host_method``, and ``@host_attr`` wrap those
four blanks and handle the underlying Numba typing, data-model, and lowering
registrations on the host target without polluting ``@cuda.jit``.
"""

from __future__ import annotations

import dataclasses
import inspect
import operator
import types as pytypes
import typing as pytyping
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from numba_cuda_mlir.lowering_registry import LoweringRegistry
from numba_cuda_mlir.models import PrimitiveModel, register_model
from numba_cuda_mlir.numba_cuda import types, typing
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.np import numpy_support
from numba_cuda_mlir.numba_cuda.typing.templates import (
    AbstractTemplate,
    AttributeTemplate,
    Registry as TypingRegistry,
    signature as make_signature,
)
from numba_cuda_mlir.numba_cuda.typing.typeof import Purpose, typeof

# Host-scoped registries installed on experimental.host.descriptor.target so
# host_jit extensions never collide with @cuda.jit registrations.
host_typing_registry = TypingRegistry()
host_lowering_registry = LoweringRegistry()


# ---------------------------------------------------------------------------
# Host type admission & host-scoped typeof
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostType:
    """One registered type family admitted to ``host_jit``.

    ``ctype`` returns the ``ctypes`` type for a native host ABI slot and may be
    ``None`` for a compile-only type (compiles to MLIR and is inspectable via
    ``inspect_mlir()``, but is not directly host-callable).
    """

    name: str
    match: Callable[[types.Type], bool]
    ctype: Callable[[types.Type], Any] | None = None

    @property
    def executable(self) -> bool:
        return self.ctype is not None


_host_types: list[HostType] = []
_host_typeof: list[tuple[type, Callable[[Any], types.Type]]] = []


def register_host_type(name, match, *, ctype=None):
    """Admit a family of Numba types to ``host_jit`` (later entries win)."""
    entry = HostType(name=name, match=match, ctype=ctype)
    _host_types.append(entry)
    return entry


def lookup(typ) -> HostType | None:
    typ = types.unliteral(typ)
    for entry in reversed(_host_types):
        if entry.match(typ):
            return entry
    return None


def _is_extension_tuple(typ) -> bool:
    """True for a non-empty tuple containing at least one non-scalar host type."""
    return (
        isinstance(typ, types.BaseTuple)
        and len(typ) > 0
        and all(is_supported(elem) for elem in typ)
        and any(not _is_host_scalar(types.unliteral(elem)) for elem in typ)
    )


def is_supported(typ) -> bool:
    typ = types.unliteral(typ)
    return isinstance(typ, types.NoneType) or lookup(typ) is not None or _is_extension_tuple(typ)


def is_executable(typ) -> bool:
    typ = types.unliteral(typ)
    if isinstance(typ, types.NoneType):
        return True
    entry = lookup(typ)
    return entry is not None and entry.executable


def check_supported(typ, what="value", error=TypingError):
    if is_supported(typ):
        return typ
    known = ", ".join(sorted({entry.name for entry in _host_types})) or "nothing"
    raise error(
        f"host_jit does not support {what} of type {typ}; registered host types are: {known}"
    )


def native_ctype(typ):
    typ = types.unliteral(typ)
    entry = lookup(typ)
    if entry is None:
        check_supported(typ)
    if not entry.executable:
        raise TypeError(
            f"host_jit can compile {typ} but cannot yet call it: "
            f"the '{entry.name}' host type has no native host representation"
        )
    return entry.ctype(typ)


def typeof_host(value, purpose=Purpose.argument) -> types.Type:
    """Type *value* for ``host_jit``, checking ``@host_type`` registrations first."""
    for py_type, converter in reversed(_host_typeof):
        if isinstance(value, py_type):
            return converter(value)
    return typeof(value, purpose)


def try_typeof_host(value) -> types.Type | None:
    """Return a host extension type for *value*, or ``None`` if none matches."""
    for py_type, converter in reversed(_host_typeof):
        if isinstance(value, py_type):
            return converter(value)
    return None


# ---------------------------------------------------------------------------
# Built-in scalar registration (self-hosted on the same mechanism)
# ---------------------------------------------------------------------------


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


def is_builtin_scalar(typ) -> bool:
    typ = types.unliteral(typ)
    return _is_host_scalar(typ)


register_host_type(
    "boolean, integer and float32/float64 scalars",
    _is_host_scalar,
    ctype=_scalar_ctype,
)


# ---------------------------------------------------------------------------
# Static (compile-time literal) annotation marker
# ---------------------------------------------------------------------------


class _StaticAnnotation:
    """Annotation marker denoting a compile-time constant parameter."""

    def __init__(self, allowed):
        self.allowed = _flatten_allowed(allowed)

    def __or__(self, other):
        return _StaticAnnotation((*self.allowed, other))

    def __ror__(self, other):
        return _StaticAnnotation((other, *self.allowed))

    def accepts(self, value) -> bool:
        if any(a is Any or a is object for a in self.allowed):
            return True
        return isinstance(value, self.allowed)


def _flatten_allowed(item) -> tuple[type, ...]:
    if item is None:
        return (type(None),)
    if isinstance(item, _StaticAnnotation):
        return item.allowed
    if isinstance(item, tuple):
        out = []
        for elem in item:
            out.extend(_flatten_allowed(elem))
        return tuple(out)
    origin = pytyping.get_origin(item)
    if origin in (pytyping.Union, pytypes.UnionType):
        out = []
        for elem in pytyping.get_args(item):
            out.extend(_flatten_allowed(elem))
        return tuple(out)
    return (item,)


class Static:
    """Annotate a parameter as a compile-time constant (e.g. ``axis: Static[int]``)."""

    def __class_getitem__(cls, item):
        return _StaticAnnotation(item)


def _extract_static(annotation) -> _StaticAnnotation | None:
    if isinstance(annotation, _StaticAnnotation):
        return annotation
    origin = pytyping.get_origin(annotation)
    if origin in (pytyping.Union, pytypes.UnionType):
        args = pytyping.get_args(annotation)
        if any(isinstance(a, _StaticAnnotation) for a in args):
            return _StaticAnnotation(args)
    return None


# ---------------------------------------------------------------------------
# @host_type
# ---------------------------------------------------------------------------


def host_type(python_type=None, *, name: str | None = None, ctype=None):
    """Declare a host extension type from a plain annotated class.

    The decorated class specifies two blanks:

    - ``from_object(cls, obj)`` (required when ``python_type`` is given):
      extract static specialization fields from a runtime Python object.
    - ``mlir_type(self)``: return the MLIR ``ir.Type`` carrying this type.

    Annotated attributes on the class become its static fields and
    automatically form its cache key, equality, and display name.
    """

    def decorate(cls):
        if "mlir_type" not in cls.__dict__:
            raise TypeError(f"@host_type class {cls.__name__} must define mlir_type(self)")
        if python_type is not None and "from_object" not in cls.__dict__:
            raise TypeError(
                f"@host_type({python_type.__name__}) class {cls.__name__} "
                "must define from_object(cls, obj)"
            )

        label = name or cls.__name__

        def _format_name(self, _names=None):
            names = (
                _names if _names is not None else tuple(f.name for f in dataclasses.fields(self))
            )
            if not names:
                return label
            parts = ", ".join(f"{n}={getattr(self, n)}" for n in names)
            return f"{label}({parts})"

        namespace = {k: v for k, v in cls.__dict__.items() if k not in ("__dict__", "__weakref__")}
        host_cls = type(cls.__name__, (types.Type,), namespace)
        host_cls = dataclasses.dataclass(eq=False, repr=False)(host_cls)
        field_names = tuple(f.name for f in dataclasses.fields(host_cls))

        host_cls.name = property(lambda self, _names=field_names: _format_name(self, _names))

        if "key" not in cls.__dict__:
            if field_names:
                host_cls.key = property(
                    lambda self, _names=field_names: tuple(getattr(self, n) for n in _names)
                )
            else:
                host_cls.key = property(lambda self: self.name)

        @register_model(host_cls)
        class _HostTypeModel(PrimitiveModel):
            def __init__(self, dmm, fe_type):
                ty = fe_type.mlir_type()
                if hasattr(ty, "to_mlir"):
                    ty = ty.to_mlir()
                super().__init__(dmm, fe_type, ty)

        register_host_type(
            label,
            lambda typ, _cls=host_cls: isinstance(typ, _cls),
            ctype=ctype,
        )

        if python_type is not None:
            _host_typeof.append((python_type, host_cls.from_object))

        return host_cls

    return decorate


# ---------------------------------------------------------------------------
# @host_op / @host_method / @host_attr
# ---------------------------------------------------------------------------


def _normalize_return_type(value) -> types.Type | None:
    """Convert a user-returned type (``types.Type``, ``np.dtype``, scalar type) to a Numba type."""
    if value is None:
        return None
    if isinstance(value, types.Type):
        return value
    if isinstance(value, np.dtype):
        return numpy_support.from_dtype(value)
    if isinstance(value, type) and issubclass(value, np.generic):
        return numpy_support.from_dtype(np.dtype(value))
    if value is bool:
        return types.boolean
    if value is int:
        return types.int64
    if value is float:
        return types.float64
    raise TypeError(f"cannot interpret {value!r} as a host_jit return type")


def _extract_method(cls, attr_name: str):
    fn = cls.__dict__.get(attr_name)
    if isinstance(fn, staticmethod):
        fn = fn.__func__
    if fn is None or not callable(fn):
        raise TypeError(f"{cls.__name__} must define {attr_name}(...)")
    return fn


def _safe_annotations(fn) -> dict[str, Any]:
    try:
        return pytyping.get_type_hints(fn)
    except Exception:
        return dict(getattr(fn, "__annotations__", {}))


def _is_operator(fn) -> bool:
    return getattr(fn, "__module__", None) in ("_operator", "operator")


def _type_pattern_for(annotation):
    """Map an ``infer`` parameter annotation to a Numba lowering-registry match pattern."""
    if _extract_static(annotation) is not None:
        return types.Any
    if isinstance(annotation, type) and issubclass(annotation, types.Type):
        return annotation
    return types.Any


def _lowering_patterns(infer_sig: inspect.Signature, hints: dict[str, Any]) -> list[tuple]:
    params = list(infer_sig.parameters.values())
    all_patterns = [_type_pattern_for(hints.get(p.name, Any)) for p in params]
    required = sum(1 for p in params if p.default is inspect.Parameter.empty)
    return [tuple(all_patterns[:arity]) for arity in range(required, len(params) + 1)]


def _parse_infer_call(
    infer,
    infer_sig: inspect.Signature,
    hints: dict[str, Any],
    args: tuple,
    kws: dict,
):
    """Bind call-site types to ``infer``, validate annotations, and unwrap ``Static`` literals."""
    try:
        bound = infer_sig.bind(*args, **kws)
    except TypeError:
        return None
    bound.apply_defaults()

    infer_kwargs = {}
    for name, val in bound.arguments.items():
        ann = hints.get(name, Any)
        static = _extract_static(ann)
        if static is not None:
            if isinstance(val, types.NoneType):
                py_val = None
            elif isinstance(val, types.Literal):
                py_val = val.literal_value
            elif isinstance(val, types.Type):
                # Runtime value passed where a compile-time Static[...] was required.
                return None
            else:
                # Default Python value from infer's signature.
                py_val = val
            if not static.accepts(py_val):
                return None
            infer_kwargs[name] = py_val
        else:
            if (
                isinstance(ann, type)
                and issubclass(ann, types.Type)
                and not isinstance(types.unliteral(val), ann)
            ):
                return None
            infer_kwargs[name] = val

    return _normalize_return_type(infer(**infer_kwargs))


def _make_lower_wrapper(infer_sig: inspect.Signature, hints: dict[str, Any], lower):
    lower_params = inspect.signature(lower).parameters
    wants_result_type = "result_type" in lower_params

    def _resolve_arg(builder, name, val):
        ann = hints.get(name, Any)
        if _extract_static(ann) is not None:
            if hasattr(val, "name"):
                arg_type = builder.get_numba_type(val.name)
                if isinstance(arg_type, types.NoneType):
                    return None
                if isinstance(arg_type, types.Literal):
                    return arg_type.literal_value
                raise TypingError(
                    f"host_jit parameter {name!r} requires a compile-time constant, got {arg_type}"
                )
            return val
        return builder.load_var(val)

    def wrapper(builder, target, args, kws):
        bound = infer_sig.bind(*args, **dict(kws))
        bound.apply_defaults()

        lower_args = []
        lower_kwargs = {}
        for name, val in bound.arguments.items():
            resolved = _resolve_arg(builder, name, val)
            if infer_sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY:
                lower_kwargs[name] = resolved
            else:
                lower_args.append(resolved)

        if wants_result_type:
            lower_kwargs["result_type"] = builder.get_value_type(
                builder.get_numba_type(target.name)
            )

        result = lower(*lower_args, **lower_kwargs)
        builder.store_var(target, result)

    return wrapper


def _has_static_param(infer_sig: inspect.Signature, hints: dict[str, Any]) -> bool:
    return any(
        _extract_static(hints.get(p.name, Any)) is not None for p in infer_sig.parameters.values()
    )


def _make_call_signature(
    infer,
    infer_sig: inspect.Signature,
    hints: dict[str, Any],
    args: tuple,
    kws: dict,
    *,
    recvr=None,
):
    """Bind call-site types to ``infer`` and construct a Numba ``Signature``."""
    call_args = (recvr, *args) if recvr is not None else args
    ret = _parse_infer_call(infer, infer_sig, hints, call_args, kws)
    if ret is None:
        return None
    sig_args = (*args, *kws.values())
    return make_signature(ret, *sig_args, recvr=recvr)


def _register_callable_op(fn, infer, infer_sig, hints, lower, wrapper):
    uses_static = _has_static_param(infer_sig, hints)
    patterns = _lowering_patterns(infer_sig, hints)

    class _OpTemplate(AbstractTemplate):
        key = fn
        prefer_literal = uses_static

        def generic(self, args, kws):
            return _make_call_signature(infer, infer_sig, hints, args, dict(kws))

    _OpTemplate.__name__ = f"HostOp_{getattr(fn, '__name__', 'callable')}"

    if _is_operator(fn):
        host_typing_registry.register_global(fn)(_OpTemplate)
    else:
        host_typing_registry.register(_OpTemplate)
        host_typing_registry.register_global(fn, types.Function(_OpTemplate))

    for pattern in patterns:
        host_lowering_registry.lower(fn, *pattern)(wrapper)


def host_op(*callables):
    """Declare one or more callables or Python operators for ``host_jit``.

    The decorated class specifies two blanks:

    - ``infer(...)``: infer the return type from argument types (or ``None`` to decline).
    - ``lower(..., *, result_type)``: emit MLIR at the active insertion point
      and return the resulting ``ir.Value``.
    """
    if not callables:
        raise ValueError("@host_op requires at least one callable or operator")

    def decorate(cls):
        infer = _extract_method(cls, "infer")
        lower = _extract_method(cls, "lower")
        infer_sig = inspect.signature(infer)
        hints = _safe_annotations(infer)
        wrapper = _make_lower_wrapper(infer_sig, hints, lower)

        for fn in callables:
            _register_callable_op(fn, infer, infer_sig, hints, lower, wrapper)
        return cls

    return decorate


def host_method(host_type_cls, name: str):
    """Declare a method on a ``@host_type`` using the same ``infer``/``lower`` blanks.

    The receiver ``self`` is simply parameter 0 of both ``infer`` and ``lower``.
    """

    def decorate(cls):
        infer = _extract_method(cls, "infer")
        lower = _extract_method(cls, "lower")
        infer_sig = inspect.signature(infer)
        hints = _safe_annotations(infer)
        uses_static = _has_static_param(infer_sig, hints)
        method_key = f"{host_type_cls.__qualname__}.{name}"

        class _MethodTemplate(AbstractTemplate):
            key = method_key
            prefer_literal = uses_static

            def generic(self, args, kws):
                return _make_call_signature(
                    infer, infer_sig, hints, args, dict(kws), recvr=self.this
                )

        _MethodTemplate.__name__ = f"HostMethod_{host_type_cls.__name__}_{name}"

        class _MethodAttrTemplate(AttributeTemplate):
            key = host_type_cls

        setattr(
            _MethodAttrTemplate,
            f"resolve_{name}",
            lambda self, recvr, _tmpl=_MethodTemplate: types.BoundFunction(_tmpl, recvr),
        )
        _MethodAttrTemplate.__name__ = f"HostMethodAttr_{host_type_cls.__name__}_{name}"
        host_typing_registry.register_attr(_MethodAttrTemplate)

        wrapper = _make_lower_wrapper(infer_sig, hints, lower)
        for pattern in _lowering_patterns(infer_sig, hints):
            host_lowering_registry.lower(method_key, *pattern)(wrapper)
        return cls

    return decorate


def host_attr(host_type_cls, name: str):
    """Declare a read-only attribute on a ``@host_type`` using ``infer``/``lower``."""

    def decorate(cls):
        infer = _extract_method(cls, "infer")
        raw_lower = cls.__dict__.get("lower")
        if isinstance(raw_lower, staticmethod):
            raw_lower = raw_lower.__func__
        if raw_lower is None or not (callable(raw_lower) or hasattr(raw_lower, "lower_type")):
            raise TypeError(f"{cls.__name__} must define lower(...)")

        is_static_builder = hasattr(raw_lower, "lower_type")
        wants_result_type = (
            False if is_static_builder else "result_type" in inspect.signature(raw_lower).parameters
        )

        class _AttrTemplate(AttributeTemplate):
            key = host_type_cls

        setattr(
            _AttrTemplate,
            f"resolve_{name}",
            lambda self, recvr: _normalize_return_type(infer(recvr)),
        )
        _AttrTemplate.__name__ = f"HostAttr_{host_type_cls.__name__}_{name}"
        host_typing_registry.register_attr(_AttrTemplate)

        @host_lowering_registry.lower_getattr(host_type_cls, name)
        def _lower_attr(context, builder, target, value):
            result_type = builder.get_value_type(builder.get_numba_type(target.name))
            if is_static_builder:
                res = raw_lower.lower_type(builder.get_numba_type(value.name), result_type)
            else:
                val = builder.load_var(value)
                res = (
                    raw_lower(val, result_type=result_type) if wants_result_type else raw_lower(val)
                )
            builder.store_var(target, res)

        return cls

    return decorate
