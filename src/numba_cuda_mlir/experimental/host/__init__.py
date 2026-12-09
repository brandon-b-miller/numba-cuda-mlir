# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from numba_cuda_mlir.experimental.host.decorators import host_jit
from numba_cuda_mlir.experimental.host.extension import register_host_type

__all__ = ["host_jit", "register_host_type"]
