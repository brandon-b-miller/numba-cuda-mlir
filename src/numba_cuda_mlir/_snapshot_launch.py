# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause
"""Launching without the C extension.

The launcher's job for an ordinary kernel is to turn Python objects into the
``kernelParams`` array the driver wants and then ask the driver to run. The
second half is cuda.core's to do. The first half is ours, and it is cheaper
here than it was in C++, because the extension could only ever see the array
through ``__cuda_array_interface__`` -- a property that builds a fresh dict on
every read -- and it was reading it a second time after Python had already
read it to decide which kernel to launch.

So the protocol is read exactly once per array per launch, and everything
derived from that read is remembered against *what was read* rather than
against the object it came from. ``.dtype``, ``.shape`` and ``.strides`` are
all assignable in place on a numpy ndarray, so a memo keyed on object identity
goes stale silently; one keyed on the observation simply misses.

The values go into a buffer that outlives the launch, so a warm launch writes
only the two pointer slots per array and hands over an address.
"""

from __future__ import annotations

import ctypes

import numpy as np


# Arguments this path knows how to marshal. Anything else -- records, tensor
# maps, torch tensors reached through DLPack, datetimes -- still goes through
# the extension, which remains the complete implementation.
_INT_SCALARS = (int, np.integer)
_FLOAT_SCALARS = (float, np.floating)

# Scalars the kernel reads at a width the Numba type names exactly. Floats go
# in as their own bit pattern; integers are masked to their width so a
# negative value lands as the two's complement the kernel will read.
_FLOAT_BITS = {"float16": np.uint16, "float32": np.uint32, "float64": np.uint64}
_INT_WIDTHS = {
    "bool": 8, "int8": 8, "uint8": 8, "int16": 16, "uint16": 16,
    "int32": 32, "uint32": 32, "int64": 64, "uint64": 64,
    "intp": 64, "uintp": 64,
}


def _ensure_context():
    """Bind this thread's CUDA context, creating it if this is its first."""
    from numba_cuda_mlir.numba_cuda.cudadrv import devices

    return devices.get_context()


def _scalar_encoder(ty):
    """Turn a scalar argument into the 64-bit slot the kernel reads from."""
    name = getattr(ty, "name", None)
    bits = _FLOAT_BITS.get(name)
    if bits is not None:
        as_float = np.dtype(name).type
        return lambda v: int(as_float(v).view(bits))
    width = _INT_WIDTHS.get(name)
    if width is not None:
        mask = (1 << width) - 1
        return lambda v: int(v) & mask
    raise ValueError(f"no packing for scalar type {name!r}")


class _ArrayPlan:
    """What an array contributes to the parameter list, per observation.

    MLIR's memref calling convention wants, per array:
    ``(alloc ptr, aligned ptr, offset, sizes..., strides...)``, with strides
    counted in elements where the array interface reports them in bytes.
    """

    __slots__ = ("ndim", "sizes", "elem_strides")

    def __init__(self, shape, byte_strides, unit):
        self.ndim = len(shape)
        self.sizes = tuple(int(s) for s in shape)
        if byte_strides is None:
            strides, acc = [], 1
            for extent in reversed(self.sizes):
                strides.append(acc)
                acc *= extent
            self.elem_strides = tuple(reversed(strides))
        else:
            self.elem_strides = tuple(int(s) // unit for s in byte_strides)


def is_supported(args):
    """Whether every argument is one this path can marshal."""
    for a in args:
        cai = getattr(a, "__cuda_array_interface__", None)
        if cai is not None:
            # A structured dtype reports a void typestr. Records reach the
            # kernel as a staged copy rather than as a memref, so they stay
            # on the native path.
            typestr = cai["typestr"]
            if "V" in typestr or typestr.endswith("O"):
                return False
            continue
        if isinstance(a, _INT_SCALARS) and not isinstance(a, bool):
            continue
        if isinstance(a, _FLOAT_SCALARS):
            continue
        return False
    return True


class SnapshotLaunch:
    """A kernel prepared for one argument shape, launched through cuda.core."""

    __slots__ = (
        "_kernel", "_object_code", "_config", "_stream", "_abi",
        "_is_array", "_encode", "_slot_of", "_plans", "_observed",
        "_values", "_argv", "_params", "_scalars", "_nargs",
        "_context", "_ctx_get",
    )

    def __init__(self, cubin, func_name, array_abi, args, argtypes, grid, block,
                 shmem, cluster, cooperative, stream):
        from cuda.core import LaunchConfig, ObjectCode

        self._object_code = ObjectCode.from_cubin(cubin)
        self._kernel = self._object_code.get_kernel(func_name)
        self._abi = tuple(array_abi)
        self._stream = stream

        # A kernel launches into whatever context is current on the calling
        # thread, and a thread that has not touched CUDA yet has none -- as
        # does this one between operations, since the context is pushed and
        # popped around them. So bind one before reading which it is, and
        # check on every launch that it is still the one bound.
        from cuda.bindings.driver import cuCtxGetCurrent

        self._ctx_get = cuCtxGetCurrent
        _ensure_context()
        _, current = cuCtxGetCurrent()
        self._context = int(current)
        if not self._context:
            raise ValueError("no CUDA context to launch into")

        if cluster is None:
            config = LaunchConfig(grid=grid, block=block, shmem_size=shmem,
                                  is_cooperative=cooperative)
        else:
            # LaunchConfig counts the grid in clusters and multiplies by the
            # cluster; we count blocks. Divide, and refuse a grid that is not
            # a whole number of clusters rather than silently rounding it.
            divided = []
            for extent, c in zip(grid, cluster):
                c = c or 1
                if extent % c:
                    raise ValueError(
                        f"grid dimension {extent} is not a multiple of cluster "
                        f"dimension {c}"
                    )
                divided.append(extent // c)
            config = LaunchConfig(grid=tuple(divided), block=block, cluster=cluster,
                                  shmem_size=shmem, is_cooperative=cooperative)
        self._config = config

        self._nargs = len(args)
        self._is_array = [hasattr(a, "__cuda_array_interface__") for a in args]
        # A scalar occupies one slot but the kernel reads only as many bytes
        # as its own type, so the bits have to be the right ones at the
        # bottom of the slot: a float32 argument is not a truncated float64.
        self._encode = [
            None if self._is_array[i] else _scalar_encoder(ty)
            for i, ty in enumerate(argtypes)
        ]
        self._plans = [None] * self._nargs
        self._observed = [None] * self._nargs
        self._scalars = [None] * self._nargs

        # The slot layout is fixed by the signature, so it is computed once.
        self._slot_of = []
        slots = 0
        for i, a in enumerate(args):
            self._slot_of.append(slots)
            if self._is_array[i]:
                slots += 3 + 2 * len(a.__cuda_array_interface__["shape"])
            else:
                slots += 1

        self._values = (ctypes.c_uint64 * max(slots, 1))()
        base = ctypes.addressof(self._values)
        self._argv = (ctypes.c_void_p * max(slots, 1))(
            *[base + 8 * i for i in range(slots)]
        )
        self._params = ctypes.cast(self._argv, ctypes.c_void_p).value if slots else 0

    def __call__(self, args):
        from cuda.core import launch

        _, current = self._ctx_get()
        if int(current) != self._context:
            # Either this thread has not bound a context yet, or it is between
            # operations. Bind and look again; a context that is genuinely
            # different belongs to the native launcher, not to us.
            _ensure_context()
            _, current = self._ctx_get()
            if int(current) != self._context:
                return NotImplemented

        values = self._values
        plans = self._plans
        observed = self._observed
        slot_of = self._slot_of
        array_index = 0

        for i in range(self._nargs):
            base = slot_of[i]
            arg = args[i]
            if not self._is_array[i]:
                values[base] = self._encode[i](arg)
                continue

            # The one read. Everything below comes out of it.
            cai = arg.__cuda_array_interface__
            key = (cai["shape"], cai["strides"], cai["typestr"])
            if observed[i] != key:
                unit = self._abi[array_index][0] if array_index < len(self._abi) else 1
                plan = _ArrayPlan(key[0], key[1], unit)
                plans[i] = plan
                observed[i] = key
                values[base + 2] = 0
                for d in range(plan.ndim):
                    values[base + 3 + d] = plan.sizes[d]
                    values[base + 3 + plan.ndim + d] = (
                        plan.elem_strides[d] & 0xFFFFFFFFFFFFFFFF
                    )
            ptr = cai["data"][0]
            values[base] = ptr
            values[base + 1] = ptr
            array_index += 1

        launch(self._stream, self._config, self._kernel, params=self._params)
