"""Forward propagation of a mask to the far field."""
import numpy as np

from .fft import fft2c

PAD = 2  # zero-padding factor; pad=1 hides the speckle between samples


def propagate(field, pad=PAD):
    """Far-field intensity |F{field}|² with the mask embedded in a pad·N grid."""
    N = field.shape[0]
    M = pad * N
    f = np.zeros((M, M), dtype=complex)
    s = (M - N) // 2
    f[s:s + N, s:s + N] = field
    return np.abs(fft2c(f)) ** 2


def remove_zero_order(field, A_in):
    """Subtract the mask's uniform component (its projection onto A_in), as a small
    focal-plane stop would. Used for amplitude masks."""
    return field - (np.vdot(A_in, field) / np.vdot(A_in, A_in)) * A_in
