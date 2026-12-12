from importlib import import_module
from typing import Any, cast

import numpy as np
from array_api._2024_12 import Array
from array_api_compat import array_namespace
from numba import njit, prange

from ._kernels import _build_jacobi
from ._lgamma import binom, lgamma

_CHEBYSHEV_DIMENSION = 2
_CUDA_THREADS = 128

_jacobi_cpu = _build_jacobi(njit(fastmath=False))


@njit(fastmath=False, parallel=True, cache=True)
def _jacobi_batch_cpu(x: Any, alpha: Any, beta: Any, out: Any) -> None:
    for row in prange(x.shape[0]):
        _jacobi_cpu(x[row], alpha[row], beta[row], out[row])


def _get_cuda_mod() -> Any:
    return cast("Any", import_module("._cuda", __package__))


def _contiguous_1d(xp: Any, arr: Any, dtype: Any) -> Any:
    arr = xp.reshape(arr, (-1,))
    if arr.dtype != dtype:
        arr = xp.astype(arr, dtype)
    if hasattr(arr, "contiguous"):
        return arr.contiguous()
    if not getattr(arr, "flags", None) or not arr.flags.c_contiguous:
        return xp.asarray(arr, copy=True)
    return arr


def jacobi_all(
    x: Array,
    *,
    alpha: Array,
    beta: Array,
    n_end: int,
) -> Array:
    """
    Compute the Jacobi polynomials of order {0, ..., n_end - 1} at the points x.

    (...) -> (..., n_end)

    Parameters
    ----------
    x : Array
        X
    alpha : Array
        Alpha
    beta : Array
        Beta
    n_end : int
        The maximum order of the polynomials.

    Returns
    -------
    Array
        The values of the Jacobi polynomials at the points x of order {0,...,n_end-1}.

    """
    xp = array_namespace(x, alpha, beta)
    x, alpha, beta = xp.broadcast_arrays(x, alpha, beta)
    shape = x.shape
    dtype = xp.result_type(x, alpha, beta, xp.float32)
    x_1d = _contiguous_1d(xp, x, dtype)
    alpha_1d = _contiguous_1d(xp, alpha, dtype)
    beta_1d = _contiguous_1d(xp, beta, dtype)
    batch_size = x_1d.shape[0]
    out = xp.empty((batch_size, n_end), dtype=dtype, device=x.device)
    if batch_size > 0 and n_end > 0:
        if "cuda" in str(x.device).lower():
            cm = _get_cuda_mod()
            cuda = cm.cuda
            blocks = (batch_size + _CUDA_THREADS - 1) // _CUDA_THREADS
            cm.jacobi_batch_cuda[blocks, _CUDA_THREADS](
                cuda.as_cuda_array(x_1d),
                cuda.as_cuda_array(alpha_1d),
                cuda.as_cuda_array(beta_1d),
                cuda.as_cuda_array(out),
            )
            cuda.synchronize()
        else:
            _jacobi_batch_cpu(
                np.asarray(x_1d), np.asarray(alpha_1d), np.asarray(beta_1d), np.asarray(out)
            )
    return xp.reshape(out, (*shape, n_end))


def log_jacobi_normalization_constant(*, alpha: Array, beta: Array, n: Array) -> Array:
    """
    Compute the log of normalization constant of the Jacobi polynomials of order n.

    Parameters
    ----------
    alpha : Array
        Alpha
    beta : Array
        Beta
    n : Array
        The order of the Jacobi polynomial.

    Returns
    -------
    Array
        The log of the normalization constant.

    """
    xp = array_namespace(alpha, beta, n)
    logupper = xp.log(2 * n + alpha + beta + 1) + lgamma(n + alpha + beta + 1.0) + lgamma(n + 1.0)
    loglower = np.log(2) * (alpha + beta + 1) + lgamma(n + alpha + 1.0) + lgamma(n + beta + 1.0)
    return 0.5 * (logupper - loglower)


def jacobi_normalization_constant(*, alpha: Array, beta: Array, n: Array) -> Array:
    """
    Compute the normalization constant of the Jacobi polynomials of order n.

    Parameters
    ----------
    alpha : Array
        Alpha
    beta : Array
        Beta
    n : Array
        The order of the Jacobi polynomial.

    Returns
    -------
    Array
        The normalization constant.

    """
    xp = array_namespace(alpha, beta, n)
    return xp.exp(log_jacobi_normalization_constant(alpha=alpha, beta=beta, n=n))


def gegenbauer_all(x: Array, *, alpha: Array, n_end: int) -> Array:
    """
    Compute the Gegenbauer polynomials of order {0, ..., n_end - 1} at the points x.

    (...) -> (..., n_end)

    Parameters
    ----------
    x : Array
        X
    alpha : Array
        Alpha
    n_end : int
        The maximum order of the polynomials.

    Returns
    -------
    Array
        The values of the Gegenbauer polynomials at the points x of order {0,...,n_end-1}.

    """
    xp = array_namespace(x, alpha)
    x, alpha = xp.broadcast_arrays(x, alpha)
    n = xp.arange(0, n_end, dtype=x.dtype, device=x.device)[(None,) * x.ndim + (slice(None),)]
    alpha = xp.asarray(alpha - 1 / 2, dtype=x.dtype, device=x.device)
    alpha_ = alpha[..., None]
    log_coef = xp.astype(
        lgamma(2.0 * alpha_ + 1.0 + n)
        - lgamma(2.0 * alpha_ + 1.0)
        - (lgamma(alpha_ + 1.0 + n) - lgamma(alpha_ + 1.0)),
        x.dtype,
    )
    return xp.exp(log_coef) * jacobi_all(x, alpha=alpha, beta=alpha, n_end=n_end)


def legendre_all(x: Array, *, ndim: Array, n_end: int) -> Array:
    """
    Compute the generalized Legendre polynomials of order {0, ..., n_end - 1} at the points x.

    The shape of x should be broadcastable to a common shape.

    (...) -> (..., n_end)

    Parameters
    ----------
    x : Array
        X
    ndim : int
        The dimension of the space.
    n_end : int
        The maximum order of the polynomials.

    Returns
    -------
    Array
        The values of the generalized Legendre polynomials at the points x of order {0,...,n_end-1}.

    """
    # return jacobi(x, alpha=xp.asarray((ndim-3)/2),
    # beta=xp.asarray((ndim-3)/2), n_end=n_end)
    xp = array_namespace(x, ndim)
    x, ndim = xp.broadcast_arrays(x, xp.asarray(ndim))
    n = xp.arange(0, n_end, dtype=x.dtype, device=x.device)[(None,) * x.ndim + (slice(None),)]
    return xp.where(
        ndim[..., None] == _CHEBYSHEV_DIMENSION,
        # Chebyshev polynomials of the first kind
        xp.cos(n * xp.acos(x)[..., None]),
        gegenbauer_all(x, alpha=(ndim - 2) / 2, n_end=n_end)
        / binom(n + ndim[..., None] - 3, ndim[..., None] - 3),
    )
