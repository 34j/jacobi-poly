from importlib import import_module
from typing import Any, cast

from ._kernels import _build_jacobi

cuda = cast("Any", import_module("numba_cuda_mlir.cuda"))

_jacobi_cuda_dev = _build_jacobi(cuda.jit(device=True, fastmath=False))


@cuda.jit(fastmath=False, cache=True)
def jacobi_batch_cuda(x: Any, alpha: Any, beta: Any, out: Any) -> None:
    row = cuda.grid(1)
    if row < x.shape[0]:
        _jacobi_cuda_dev(x[row], alpha[row], beta[row], out[row])
