"""Centered, unitary 2-D FFT helpers.

Convention: DC sits at the array center (index N//2) in both planes.
These are the only FFT calls used anywhere in the package.
"""
import numpy as np


def fft2c(x):
    """Centered unitary forward 2-D FFT."""
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x), norm="ortho"))


def ifft2c(X):
    """Centered unitary inverse 2-D FFT."""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(X), norm="ortho"))
