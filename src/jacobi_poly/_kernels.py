from typing import Any


def _build_jacobi(compile_fn: Any) -> Any:
    """Bind the Jacobi recurrence to a CPU njit or CUDA-MLIR device compiler.

    Returns
    -------
    Any
        Compiled single-row Jacobi fill function.

    """

    @compile_fn
    def jacobi_fill(x: Any, alpha: Any, beta: Any, out: Any) -> None:
        n_end = out.shape[0]
        if n_end > 0:
            out[0] = 1.0
        if n_end > 1:
            out[1] = (alpha + 1) + (alpha + beta + 2) * (x - 1) / 2
        for n in range(2, n_end):
            a = n + alpha
            b = n + beta
            c = a + b
            d = (c - 1) * (c * (c - 2) * x + (a - b) * (c - 2 * n)) * out[n - 1] - 2 * (a - 1) * (
                b - 1
            ) * c * out[n - 2]
            out[n] = d / (2 * n * (c - n) * (c - 2))

    return jacobi_fill
