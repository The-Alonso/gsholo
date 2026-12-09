"""Gerchberg–Saxton for the two masks (decisions E3–E5: see DESIGN.md).

Phase mask:     |m| = 1, continuous phase (quantized afterwards, E3).
Amplitude mask: 0 ≤ m ≤ 1, continuous, thresholded once at the end to 50% clear (E4).
Both start from a seeded random initial guess (E5).
"""
import numpy as np

from .fft import fft2c, ifft2c


def gerchberg_saxton(A_in, T, n_iter, seed=0):
    """Phase-only GS.

    A_in : (N,N) mask-plane amplitude (illumination)
    T    : (N,N) far-field target amplitude, e.g. sqrt(target intensity). Its overall
           scale does not matter: only the phase of each update is kept.
    Returns phi (N,N) in [-π, π) and errors (n_iter,) with E_k = ‖|G_k| − T‖,
    which is non-increasing for any T (the main correctness test).
    """
    N = A_in.shape[0]
    g = A_in * np.exp(1j * np.random.default_rng(seed).uniform(0, 2 * np.pi, (N, N)))
    errors = np.empty(n_iter)
    for k in range(n_iter):
        G = fft2c(g)
        errors[k] = np.linalg.norm(np.abs(G) - T)
        g = A_in * np.exp(1j * np.angle(ifft2c(T * np.exp(1j * np.angle(G)))))
    phi = np.angle(g)
    return np.where(phi >= np.pi, phi - 2 * np.pi, phi), errors


def _point_reflect(W):
    """Reflect a far-field region through DC (index N//2): k → −k."""
    return np.roll(W[::-1, ::-1], (1, 1), axis=(0, 1))


def _dc_disk(N, r=2):
    c = np.arange(N) - N // 2
    X, Y = np.meshgrid(c, c)
    return X**2 + Y**2 <= r**2


def amplitude_gs(A_in, T, W, n_iter, seed=0):
    """GS for a binary amplitude mask t (1 = clear).

    A real mask has a point-symmetric far field: the image comes with a 180° twin, and
    the mean transmission forms a zero-order spot. T is enforced inside window W (DC
    excluded); W's twin and the DC spot are left free; everything else is set to zero.
    The overall scale is free. Returns the binary mask t (N,N).
    """
    N = A_in.shape[0]
    W = W & ~_dc_disk(N)
    keep = W | _point_reflect(W) | _dc_disk(N)
    valid = A_in > 1e-3
    Ainv = np.where(valid, 1.0 / np.maximum(A_in, 1e-3), 0.0)
    t = np.random.default_rng(seed).uniform(size=(N, N)) * valid
    TW = T[W]
    for _ in range(n_iter):
        G = fft2c(A_in * t)
        s = np.sqrt((np.abs(G[W]) ** 2).sum() / (TW**2).sum())
        G[W] = s * TW * np.exp(1j * np.angle(G[W]))
        G[~keep] = 0
        t = np.clip(ifft2c(G).real * Ainv, 0.0, 1.0)
    return ((t > np.quantile(t[valid], 0.5)) & valid).astype(float)
