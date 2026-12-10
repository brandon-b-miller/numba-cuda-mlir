# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An OwnedPointer that outlives its allocation must not raise when collected.

A context reset retires allocation finalizers while the pointers referring to
them can still be alive. Dropping the last reference afterwards used to call
free() on memory that was already gone, and free() reports that as a double
free. Raising there is unrecoverable: the exception leaves a weakref callback
during collection, so nothing can catch it and it lands against whichever test
happens to be running.
"""

import contextlib
import gc
import sys

from numba_cuda_mlir.numba_cuda.cudadrv.driver import AutoFreePointer


@contextlib.contextmanager
def collecting_unraisable():
    """Collect what an exception escaping a weakref callback reports.

    Such an exception never propagates -- the interpreter prints it and carries
    on -- so a test that only calls gc.collect() cannot see it.
    """
    caught = []
    previous = sys.unraisablehook
    sys.unraisablehook = caught.append
    try:
        yield caught
    finally:
        sys.unraisablehook = previous


class _FakeContext:
    """Stands in for a CUDA context; the pointer only stores it."""


def _allocation(freed):
    """An owning pointer whose count reaches zero once its owners are gone."""
    return AutoFreePointer(_FakeContext(), pointer=1, size=8, finalizer=lambda: freed.append(1))


def test_owner_collected_after_its_allocation_was_released():
    freed = []
    mem = _allocation(freed)
    owner = mem.own()

    # What a context reset amounts to for this allocation.
    mem._finalizer()
    assert freed == [1]
    assert not mem._finalizer.alive

    with collecting_unraisable() as unraisable:
        del owner
        gc.collect()

    assert unraisable == [], f"collection raised {unraisable[0].exc_value!r}"
    # And the allocation was not released a second time.
    assert freed == [1]


def test_owner_collected_normally_still_frees():
    """The ordinary path must still free, or the test above proves nothing."""
    freed = []
    mem = _allocation(freed)
    owner = mem.own()
    assert freed == []

    del owner
    gc.collect()

    assert freed == [1]


def test_pointer_without_a_finalizer_is_left_alone():
    """An unmanaged pointer has no allocation to release."""
    mem = AutoFreePointer(_FakeContext(), pointer=1, size=8)
    assert not mem.is_managed
    owner = mem.own()

    del owner
    gc.collect()
