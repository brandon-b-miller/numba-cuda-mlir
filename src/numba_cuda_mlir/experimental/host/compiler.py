# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Any

from numba_cuda_mlir.experimental.host import extension
from numba_cuda_mlir.experimental.host.descriptor import target
from numba_cuda_mlir.experimental.host.execution import ExecutionEngine
from numba_cuda_mlir.experimental.host.lowering import Lower
from numba_cuda_mlir.experimental.host.optimization import lower_to_llvm_dialect
from numba_cuda_mlir import mlir_compiler
from numba_cuda_mlir.mlir_lowering import get_mlir_module_str
from numba_cuda_mlir.numba_cuda import compiler, types, typing
from numba_cuda_mlir.numba_cuda.core.compiler_lock import global_compiler_lock
from numba_cuda_mlir.numba_cuda.core.errors import TypingError
from numba_cuda_mlir.numba_cuda.core.compiler_machinery import register_pass
from numba_cuda_mlir.numba_cuda.core.target_extension import target_override
from numba_cuda_mlir.numba_cuda.flags import Flags


@dataclass
class HostCompileResult:
    """Hold one compiled host specialization.

    Contains its signature, function descriptor, compiler metadata, and host
    and LLVM-dialect IR snapshots. The entry point is a Python-callable wrapper;
    the retained execution engine owns the native code and runtime callbacks.
    """

    signature: typing.Signature
    fndesc: Any
    mlir: str
    llvm_mlir: str
    entry_point: Any
    execution_engine: Any
    metadata: dict[str, Any]


@register_pass(mutates_CFG=True, analysis_only=False)
class Backend(mlir_compiler.MLIRBackend):
    _name = "host_backend"

    def run_pass(self, state):
        extension.check_supported(state.return_type, "a return value")
        return super().run_pass(state)

    def create_lowerer(self, state, fndesc):
        return Lower(state.targetctx, fndesc, state.func_ir, state.metadata)


@global_compiler_lock
def compile_host_mlir(pyfunc, return_type, args, targetoptions):
    """Run the Numba frontend and MLIR lowering, stopping at host MLIR."""
    for arg in args:
        extension.check_supported(arg, "an argument")
    if return_type is not None:
        extension.check_supported(return_type, "a return value")
    typingctx = target.typing_context
    targetctx = target.target_context
    flags = Flags()
    flags.no_compile = True
    flags.no_cpython_wrapper = True
    flags.no_cfunc_wrapper = True
    with target_override("numba_cuda_mlir_host"):
        typingctx.refresh()
        targetctx.refresh()
        cres = compiler.compile_extra(
            typingctx=typingctx,
            targetctx=targetctx,
            func=pyfunc,
            args=args,
            return_type=return_type,
            flags=flags,
            locals={},
            pipeline_class=mlir_compiler.get_compiler_class(targetoptions, backend_pass=Backend),
        )
    return cres


def compile_to_llvm_dialect(pyfunc, return_type, args, targetoptions):
    cres = compile_host_mlir(pyfunc, return_type, args, targetoptions)
    return cres, lower_to_llvm_dialect(cres)


def compile(pyfunc, return_type, args, targetoptions):
    cres = compile_host_mlir(pyfunc, return_type, args, targetoptions)
    signature = cres.signature
    # A host type may be admitted for compilation without having a native
    # representation yet. Nothing downstream of the host MLIR applies to such a
    # specialization: the conversion to LLVM dialect would have to assume a
    # host execution model its types do not have. It is inspectable, not
    # callable.
    executable = all(
        extension.is_executable(typ) for typ in (*signature.args, signature.return_type)
    )
    module = lower_to_llvm_dialect(cres) if executable else None
    engine = (
        ExecutionEngine(module, signature, cres.metadata["host_symbol_name"], targetoptions)
        if executable
        else None
    )
    return HostCompileResult(
        signature=signature,
        fndesc=cres.fndesc,
        mlir=get_mlir_module_str(cres.metadata),
        llvm_mlir=str(module) if module is not None else None,
        entry_point=engine.get_callable() if engine is not None else None,
        execution_engine=engine,
        metadata=cres.metadata,
    )
