"""Exact fast statistics for integer (8-bit) filterbank data, shared by the steps."""
import numpy as np


def median_u8(a):
    """np.median(a.astype(float32), axis=0) for 8-bit unsigned data, exactly, by counting (about 2x faster)."""
    n, nch = a.shape
    cnt = np.bincount((a.astype(np.int32) + 256 * np.arange(nch, dtype=np.int32)).ravel(),
                      minlength=256 * nch).reshape(nch, 256).cumsum(1)
    v1 = (cnt <= (n - 1) // 2).sum(1)
    v2 = (cnt <= n // 2).sum(1)
    return ((v1 + v2) / 2).astype(np.float32)


def mad_u8(a, med):
    """np.median(np.abs(a.astype(float32) - med), axis=0) for 8-bit unsigned data and med from median_u8, exactly
    (|a - med| is a multiple of 1/2: counted as integers 2|a - med|)."""
    n, nch = a.shape
    u = np.abs(2 * a.astype(np.int32) - (2 * med).astype(np.int32)[None, :])
    cnt = np.bincount((u + 511 * np.arange(nch, dtype=np.int32)).ravel(),
                      minlength=511 * nch).reshape(nch, 511).cumsum(1)
    v1 = (cnt <= (n - 1) // 2).sum(1)
    v2 = (cnt <= n // 2).sum(1)
    return ((v1 + v2) / 4).astype(np.float32)


def med_mad(x, xi=None):
    """Median and MAD (not scaled) per column of x (float32); xi: the same rows as uint8, if available (faster)."""
    if xi is not None and xi.dtype == np.uint8 and xi.shape[0] > 0:
        med = median_u8(xi)
        return med, mad_u8(xi, med)
    med = np.median(x, axis=0)
    return med, np.median(np.abs(x - med), axis=0)
