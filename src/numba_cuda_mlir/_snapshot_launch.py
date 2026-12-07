# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-2-Clause
"""Launching without the C extension.

The launcher's job for an ordinary kernel is to turn Python objects into the
``kernelParams`` array the driver wants and then ask the driver to run. The
second half is cuda.core's to do. The first half is ours, and it is cheaper
here than it was in C++, because the extension could only ever see the array
through ``__cuda_array_interface__`` -- a property that builds a fresh dict on
every read -- and it was reading it again after Python had already read it to
decide which kernel to launch.

So the protocol is read exactly once per array per launch, by :func:`observe`,
and everything else comes out of that read: which prepared launch to use, and
the numbers to put in its parameter buffer. The key :func:`observe` returns
fixes every array property the kernel was compiled against -- dtype, ndim,
layout, readonly, and whether the pointer meets its dtype's alignment -- so a
launch found under it was compiled for these arguments.

``.dtype``, ``.shape`` and ``.strides`` are all assignable in place on a numpy
ndarray, so a memo keyed on object identity goes stale silently; one keyed on
the observation simply misses.

The values go into a buffer that outlives the launch, so a warm launch writes
only the two pointer slots per array and hands over an address.
"""

from __future__ import annotations

import ctypes
import threading

import numpy as np

from numba_cuda_mlir.numba_cuda import config as cuda_config

# Scalars whose Numba type follows from the Python class alone. A Python int
# is the exception -- it is only an int64 while it fits in one -- so it is
# range-checked where it is observed.
_SCALAR_CLASSES = frozenset(
    (bool, int, float)
    + tuple(
        getattr(np, name)
        for name in (
            "bool_", "int8", "int16", "int32", "int64",
            "uint8", "uint16", "uint32", "uint64",
            "float16", "float32", "float64",
        )
        if hasattr(np, name)
    )
)

_INT64_MIN = -(1 << 63)
_UINT64_MAX = (1 << 64) - 1

# Scalars the kernel reads at a width the Numba type names exactly. Floats go
# in as their own bit pattern; integers are masked to their width so a
# negative value lands as the two's complement the kernel will read.
_FLOAT_BITS = {"float16": np.uint16, "float32": np.uint32, "float64": np.uint64}
_INT_WIDTHS = {
    "bool": 8, "int8": 8, "uint8": 8, "int16": 16, "uint16": 16,
    "int32": 32, "uint32": 32, "int64": 64, "uint64": 64,
    "intp": 64, "uintp": 64,
}

# What the typestr implies, remembered per distinct typestr. Building a
# dtype to ask is not free and this runs per array per launch.
#
# A void typestr is the one case where the interface does not name the real
# dtype -- a record, or a bfloat16 carried as two bytes -- and there the
# compiled kernel follows the owner's dtype instead, so those are refused.
_TYPESTR_INFO = {}


def _typestr_info(typestr):
    """``(itemsize, alignment)`` for a typestr, or None if not ours."""
    info = _TYPESTR_INFO.get(typestr)
    if info is None:
        try:
            dtype = np.dtype(typestr)
        except TypeError:
            info = False
        else:
            info = (
                False
                if dtype.char == "V" or dtype.fields or dtype.itemsize <= 0
                else (dtype.itemsize, dtype.alignment)
            )
        _TYPESTR_INFO[typestr] = info
    return info or None


_LAYOUT_CODE = {"C": 0, "F": 1, "A": 2}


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


def _layout(ndim, shape, strides, itemsize):
    """The Numba layout character for an array with these strides."""
    if ndim == 0 or strides is None:
        return "C"

    stride = itemsize
    c_strides = []
    for extent in reversed(shape):
        c_strides.append(stride)
        stride *= extent
    c_strides.reverse()
    if strides == tuple(c_strides):
        return "C"

    stride = itemsize
    f_strides = []
    for extent in shape:
        f_strides.append(stride)
        stride *= extent
    if strides == tuple(f_strides):
        return "F"

    return "A"


def observe(args):
    """Read each argument once; return ``(key, reads)`` or None.

    ``key`` identifies the prepared launch to use. ``reads`` carries what the
    packing needs, so nothing is read from the arguments a second time.

    None means some argument is not one this path can marshal -- a record, a
    dtype the owner normalises to something the interface does not name, an
    int too wide to be an int64 -- and the native launcher handles it.
    """
    key = []
    reads = []
    add_key = key.append
    add_read = reads.append
    for a in args:
        # Arrays are the common case, so look for an interface before
        # testing whether this is a scalar class we know.
        cai = getattr(a, "__cuda_array_interface__", None)
        if cai is None:
            cls = type(a)
            if cls not in _SCALAR_CLASSES:
                return None
            if cls is int and not (_INT64_MIN <= a <= _UINT64_MAX):
                return None
            add_key(cls)
            add_read(None)
            continue

        try:
            typestr = cai["typestr"]
            ptr, readonly = cai["data"]
            shape = cai["shape"]
            strides = cai["strides"]
            stream = cai["stream"]
        except (KeyError, TypeError, ValueError):
            return None

        info = _TYPESTR_INFO.get(typestr)
        if info is None:
            info = _typestr_info(typestr)
            if info is None:
                return None
        elif info is False:
            return None
        itemsize = info[0]
        ndim = len(shape)

        # Everything here comes out of the interface rather than the object's
        # own attributes, which is both cheaper -- cupy recomputes .shape and
        # .strides on every access -- and closer to the truth, since the
        # interface is what the parameters are packed from.
        if strides is None:
            # Contiguous, and then every stride is a whole number of items.
            code = (ndim << 3) | (not ptr % info[1])
        else:
            code = (
                (ndim << 3)
                | (_LAYOUT_CODE[_layout(ndim, shape, strides, itemsize)] << 1)
                | (not ptr % info[1] and not any(s % itemsize for s in strides))
            )
        if readonly:
            code = -code - 1
        add_key((type(a), typestr, code))
        add_read((ptr, shape, strides, stream))

    return tuple(key), reads


class SnapshotLaunch:
    """A kernel prepared for one observation, launched through cuda.core."""

    __slots__ = (
        "_kernel", "_object_code", "_config", "_stream", "_abi",
        "_is_array", "_encode", "_slot_of", "_sized", "_nargs",
        "_values", "_view", "_argv", "_params", "_context", "_ctx_get",
        "_ext_streams", "_stream_ptr", "_lock",
    )

    def __init__(self, cubin, func_name, array_abi, args, argtypes, grid, block,
                 shmem, cluster, cooperative, stream):
        from cuda.core import LaunchConfig, ObjectCode

        self._object_code = ObjectCode.from_cubin(cubin)
        self._kernel = self._object_code.get_kernel(func_name)
        self._abi = tuple(array_abi)
        self._stream = stream
        self._ext_streams = {}
        # The parameter buffer outlives the launch so a warm launch can write
        # only the slots that changed, which means two threads launching the
        # same kernel share it. Filling it and handing its address to the
        # driver has to be one step, or the second thread's pointers are the
        # ones the first thread launches with.
        self._lock = threading.Lock()
        # Work already queued on the stream we launch on is ordered before
        # this launch, so an array whose producer last wrote it there needs
        # no waiting. Arrays produced anywhere else still do.
        try:
            self._stream_ptr = int(stream.handle)
        except (AttributeError, TypeError, ValueError):
            self._stream_ptr = None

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

        # MLIR's memref calling convention wants, per array, (alloc ptr,
        # aligned ptr, offset, sizes..., strides...), each its own kernel
        # parameter. The layout is fixed by the signature, so it is built
        # once; only the shape-dependent slots are rewritten, and only when
        # the shape changes.
        self._slot_of = []
        slots = 0
        for i, a in enumerate(args):
            self._slot_of.append(slots)
            if self._is_array[i]:
                slots += 3 + 2 * len(a.__cuda_array_interface__["shape"])
            else:
                slots += 1
        self._sized = [None] * self._nargs

        self._values = (ctypes.c_uint64 * max(slots, 1))()
        # Written through a memoryview rather than the ctypes array itself,
        # which costs about half as much per slot for the same bytes.
        self._view = memoryview(self._values).cast("B").cast("Q")
        base = ctypes.addressof(self._values)
        self._argv = (ctypes.c_void_p * max(slots, 1))(
            *[base + 8 * i for i in range(slots)]
        )
        self._params = ctypes.cast(self._argv, ctypes.c_void_p).value if slots else 0

    def _sync_producer(self, stream_ptr):
        """Wait on the stream the array's producer last wrote it on."""
        external = self._ext_streams.get(stream_ptr)
        if external is None:
            external = _ensure_context().create_external_stream(stream_ptr)
            self._ext_streams[stream_ptr] = external
        external.synchronize()

    def __call__(self, args, reads):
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

        values = self._view
        slot_of = self._slot_of
        sized = self._sized
        sync = cuda_config.CUDA_ARRAY_INTERFACE_SYNC
        synced = self._stream_ptr  # never wait on the stream we launch on
        array_index = 0

        with self._lock:
            for i in range(self._nargs):
                base = slot_of[i]
                read = reads[i]
                if read is None:
                    values[base] = self._encode[i](args[i])
                    continue

                ptr, shape, strides, stream_ptr = read
                if stream_ptr is not None and sync and stream_ptr != synced:
                    # Arguments commonly share a producer; waiting on it once
                    # is as ordered as waiting on it per argument.
                    self._sync_producer(stream_ptr)
                    synced = stream_ptr

                # Compared field by field: building a tuple to compare against
                # would allocate one per array on every launch.
                was = sized[i]
                if was is None or was[0] != shape or was[1] != strides:
                    unit = (
                        self._abi[array_index][0]
                        if array_index < len(self._abi)
                        else 1
                    )
                    ndim = len(shape)
                    if strides is None:
                        element_strides, acc = [], 1
                        for extent in reversed(shape):
                            element_strides.append(acc)
                            acc *= extent
                        element_strides.reverse()
                    else:
                        # The interface counts strides in bytes; the memref
                        # counts them in elements.
                        element_strides = [s // unit for s in strides]
                    values[base + 2] = 0
                    for d in range(ndim):
                        values[base + 3 + d] = shape[d]
                        values[base + 3 + ndim + d] = (
                            element_strides[d] & 0xFFFFFFFFFFFFFFFF
                        )
                    sized[i] = (shape, strides)

                values[base] = ptr
                values[base + 1] = ptr
                array_index += 1

            launch(self._stream, self._config, self._kernel, params=self._params)
