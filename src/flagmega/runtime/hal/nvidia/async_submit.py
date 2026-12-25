# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Submit CUDA work to an explicit stream from a current device context."""

import ctypes
from functools import lru_cache
from weakref import finalize

from flagmega.errors import RuntimeContractError


class CudaAsyncSubmit:
    def __init__(self):
        self._library = ctypes.CDLL("libcuda.so.1")
        pointer = ctypes.c_void_p
        signatures = {
            "cuMemcpyHtoDAsync_v2": (ctypes.c_uint64, pointer, ctypes.c_size_t, pointer),
            "cuStreamWaitEvent": (pointer, pointer, ctypes.c_uint),
            "cuEventRecord": (pointer, pointer),
            "cuGraphInstantiateWithFlags": (ctypes.POINTER(pointer), pointer, ctypes.c_uint64),
            "cuGraphLaunch": (pointer, pointer),
            "cuGraphExecDestroy": (pointer,),
        }
        for name, argtypes in signatures.items():
            function = getattr(self._library, name)
            function.argtypes = argtypes
            function.restype = ctypes.c_int
            setattr(self, name, function)

    @staticmethod
    def check(result):
        if result:
            raise RuntimeContractError(f"CUDA asynchronous submission failed with status {result}.")

    def instantiate(self, graph):
        return CudaGraphExec(graph, self)


class CudaGraphExec:
    def __init__(self, graph, driver):
        # Keep the PyTorch capture and its memory pool alive for the exec.
        self._graph = graph
        self._driver = driver
        handle = ctypes.c_void_p()
        driver.check(driver.cuGraphInstantiateWithFlags(ctypes.byref(handle), graph.raw_cuda_graph(), 0))
        self._handle = handle
        finalize(self, driver.cuGraphExecDestroy, handle).atexit = False

    @property
    def handle(self):
        return self._handle

    def launch(self, stream):
        self._driver.check(self._driver.cuGraphLaunch(self._handle, stream))


@lru_cache(maxsize=1)
def cuda_async_submit():
    return CudaAsyncSubmit()
