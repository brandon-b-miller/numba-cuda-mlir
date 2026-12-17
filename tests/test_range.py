# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from numba_cuda_mlir import cuda
import numpy as np
import logging
import pytest

logging.basicConfig(level=logging.DEBUG)


def test_range1():
    @cuda.jit
    def k(x: cuda.DeviceNDArray):
        for i in range(5):
            x[0] += i

    x = cuda.to_device(np.zeros(1, dtype=np.int32))
    k[1, 1](x)
    x = x.copy_to_host()
    assert x[0] == sum(range(5))


def test_range2():
    @cuda.jit
    def k(x: cuda.DeviceNDArray):
        for i in range(3, 7):
            x[0] += i

    x = cuda.to_device(np.zeros(1, dtype=np.int32))
    k[1, 1](x)
    x = x.copy_to_host()
    assert x[0] == sum(range(3, 7))


def test_range3():
    @cuda.jit
    def k(x: cuda.DeviceNDArray):
        for i in range(3, 10, 2):
            x[0] += i

    x = cuda.to_device(np.zeros(1, dtype=np.int32))
    k[1, 1](x)
    x = x.copy_to_host()
    assert x[0] == sum(range(3, 10, 2))


def test_range_neg_stride():
    @cuda.jit
    def k(x: cuda.DeviceNDArray):
        for i in range(10, 3, -2):
            x[0] += i

    x = cuda.to_device(np.zeros(1, dtype=np.int32))
    k[1, 1](x)
    x = x.copy_to_host()
    assert x[0] == sum(range(10, 3, -2))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("debug", [False, True])
def test_range_zero_step_skips_body(dtype, debug):
    @cuda.jit(debug=debug, opt=not debug)
    def count(out, start, stop, step):
        for _ in range(start, stop, step):
            out[0] += 1
        out[1] = 1

    out = cuda.to_device(np.zeros(2, dtype=np.int64))
    args = (out, dtype(10), dtype(0), dtype(0))
    if debug:
        with pytest.raises(ZeroDivisionError):
            count[1, 1](*args)
    else:
        count[1, 1](*args)
    np.testing.assert_array_equal(out.copy_to_host(), [0, 1])


@pytest.mark.parametrize(
    "args,expected",
    [
        ((-(2**63), 2**63 - 1, 2**63 - 1), 3),
        ((2**63 - 1, -(2**63), -(2**63)), 2),
        ((np.int8(-128), np.int8(127), np.int8(1)), 255),
        ((np.uint64(0), np.uint64(2**64 - 1), np.uint64(2**63)), 1),
        ((np.uint64(2**64 - 1), np.uint64(0), np.uint64(1)), 1),
        ((np.uint64(2**63 - 2), np.uint64(2**63 + 2), np.uint64(1)), 4),
        ((np.uint64(2**64 - 5), np.uint64(2**64 - 1), np.uint64(1)), 4),
        ((np.uint64(2**63), np.uint64(0), np.int64(-(2**63))), 1),
    ],
)
def test_range_trip_count_boundaries(args, expected):
    @cuda.jit
    def count(out, start, stop, step):
        total = 0
        for _ in range(start, stop, step):
            total += 1
        out[0] = total

    out = cuda.to_device(np.zeros(1, dtype=np.int64))
    count[1, 1](out, *args)
    assert out.copy_to_host()[0] == expected


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_range_unsigned_subtraction_underflow(dtype):
    @cuda.jit
    def count(out, x, y):
        total = 0
        for _ in range(x - y):
            total += 1
            if total == 1000:
                break
        out[0] = total

    out = cuda.to_device(np.zeros(1, dtype=np.int64))
    for x, y, expected in ((3, 5, 0), (0, 1, 0), (5, 5, 0), (5, 3, 2)):
        count[1, 1](out, dtype(x), dtype(y))
        assert out.copy_to_host()[0] == expected


@pytest.mark.parametrize(
    "stop,limit,expected",
    [
        (np.uint64(2**63), 1000, 0),
        (np.uint64(2**64 - 2), 1000, 0),
        (np.uint64(2**64 - 1), 1000, 0),
        (np.uint32(0xFFFFFFFF), 1000, 1000),
        (np.uint32(2**31), 1000, 1000),
        (np.uint16(65535), 70000, 65535),
        (np.uint8(255), 1000, 255),
    ],
)
def test_range_unsigned_single_arg(stop, limit, expected):
    @cuda.jit
    def count(out, n, cap):
        total = 0
        for _ in range(n):
            total += 1
            if total == cap:
                break
        out[0] = total

    out = cuda.to_device(np.zeros(1, dtype=np.int64))
    count[1, 1](out, stop, limit)
    assert out.copy_to_host()[0] == expected


@pytest.mark.parametrize(
    "args,expected",
    [
        ((np.uint64(6), np.uint64(0), np.int64(-1)), [6, 5, 4, 3, 2, 1]),
        ((np.uint64(6), np.uint64(0), np.int64(-2)), [6, 4, 2]),
        ((np.uint64(6), np.uint64(0), np.int32(-1)), [6, 5, 4, 3, 2, 1]),
        ((np.uint64(0), np.uint64(10), np.int64(-1)), []),
        (
            (np.uint64(2**63 + 2), np.uint64(2**63 - 2), np.int64(-1)),
            [2**63 + 2, 2**63 + 1, 2**63, 2**63 - 1],
        ),
        (
            (np.uint64(2**63 - 2), np.uint64(2**63 + 2), np.uint64(1)),
            [2**63 - 2, 2**63 - 1, 2**63, 2**63 + 1],
        ),
        (
            (np.uint64(2**64 - 5), np.uint64(2**64 - 1), np.uint64(1)),
            [2**64 - 5, 2**64 - 4, 2**64 - 3, 2**64 - 2],
        ),
    ],
)
def test_range_uint64_values(args, expected):
    @cuda.jit
    def collect(values, count, start, stop, step):
        idx = 0
        for value in range(start, stop, step):
            if idx < values.shape[0]:
                values[idx] = value
            idx += 1
            if idx == 1000:
                break
        count[0] = idx

    values = cuda.to_device(np.zeros(max(len(expected), 1), dtype=np.uint64))
    count = cuda.to_device(np.zeros(1, dtype=np.int64))
    collect[1, 1](values, count, *args)
    assert count.copy_to_host()[0] == len(expected)
    assert list(values.copy_to_host()[: len(expected)]) == expected


def test_range_uint64_literal_negative_step():
    @cuda.jit
    def collect(values, count, start, stop):
        idx = 0
        for value in range(start, stop, -1):
            if idx < values.shape[0]:
                values[idx] = value
            idx += 1
            if idx == 1000:
                break
        count[0] = idx

    values = cuda.to_device(np.zeros(6, dtype=np.uint64))
    count = cuda.to_device(np.zeros(1, dtype=np.int64))
    collect[1, 1](values, count, np.uint64(6), np.uint64(0))
    assert count.copy_to_host()[0] == 6
    assert list(values.copy_to_host()) == [6, 5, 4, 3, 2, 1]


def test_range_uint64_min_signed_diff_neg_one_step():
    @cuda.jit
    def collect(values, count, start, stop, step):
        idx = 0
        for value in range(start, stop, step):
            values[idx] = value
            idx += 1
            if idx == 5:
                break
        count[0] = idx

    values = cuda.to_device(np.zeros(5, dtype=np.uint64))
    count = cuda.to_device(np.zeros(1, dtype=np.int64))
    collect[1, 1](values, count, np.uint64(2**63), np.uint64(0), np.int64(-1))
    assert count.copy_to_host()[0] == 5
    assert list(values.copy_to_host()) == [2**63 - i for i in range(5)]


def test_range_reuse():
    @cuda.jit
    def compute(out, n):
        values = range(n)
        total = 0
        for value in values:
            total += value
        for value in values:
            total += value
        for outer in values:
            for inner in values:
                total += outer * inner
        out[0] = total

    out = cuda.to_device(np.zeros(1, dtype=np.int64))
    compute[1, 1](out, 4)
    assert out.copy_to_host()[0] == 48


if __name__ == "__main__":
    test_range1()
    test_range2()
    test_range3()
    test_range_neg_stride()
