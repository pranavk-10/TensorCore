"""Bit-exact host arithmetic for TensorCore-RTL."""
import numpy as np


def wrap32(value):
    value = np.asarray(value, dtype=np.int64)
    return ((value + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def gemm(a, b, *, bias=None, relu=False, int8=False, multiplier=1, shift=0):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("GEMM requires two compatible rank-2 operands")
    if min(*a.shape, *b.shape) < 1:
        raise ValueError("Dimensions must be positive")
    if np.any((a < -128) | (a > 127)) or np.any((b < -128) | (b > 127)):
        raise ValueError("Operands must fit signed INT8")
    if not 0 <= multiplier < 1 << 31 or not 0 <= shift <= 63:
        raise ValueError("Multiplier or shift out of range")
    result = wrap32(a @ b)
    if bias is not None:
        result = wrap32(result + np.asarray(bias, dtype=np.int64))
    if relu:
        result = np.maximum(result, 0)
    if not int8:
        return result.astype(np.int32)
    scaled = result * multiplier
    magnitude = np.abs(scaled)
    if shift:
        magnitude = (magnitude + (1 << (shift - 1))) >> shift
    rounded = np.where(scaled < 0, -magnitude, magnitude)
    return np.clip(rounded, -128, 127).astype(np.int8)


def wave_cycles(m, n, k, p):
    return sum(min(p, m-i) + min(p, n-j) + min(p, k-l) - 2
               for i in range(0, m, p) for j in range(0, n, p) for l in range(0, k, p))
