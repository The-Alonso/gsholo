"""Reconstruction metrics (see DESIGN.md).

correlation: Pearson correlation between the far field and the target (with grayscale
    preprocessing the target is the original image), both integrated onto the N-grid,
    blurred by σ = 1 grid pixel, and compared inside the image box.
efficiency:  fraction of the total far-field power that lands inside the image box.
"""
import numpy as np

BLUR_SIGMA = 1.0


def to_grid(I, pad):
    """Integrate a pad·N far field onto the N-grid (pad×pad block sum)."""
    M = I.shape[0] // pad
    return I.reshape(M, pad, M, pad).sum(axis=(1, 3))


def blur(x, sigma=BLUR_SIGMA):
    """Gaussian blur via FFT (the box sits in a dark border, so wrap-around is harmless)."""
    f = np.fft.fftfreq(x.shape[0])
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    return np.fft.ifft2(np.fft.fft2(x) * g).real


def correlation(I_far, I_target, box, pad):
    r = blur(to_grid(I_far, pad))[box]
    t = blur(I_target)[box]
    if r.std() == 0 or t.std() == 0:
        return float("nan")
    return float(np.corrcoef(r, t)[0, 1])


def efficiency(I_far, box, pad):
    big = np.kron(box, np.ones((pad, pad), dtype=bool))
    return float(I_far[big].sum() / I_far.sum())
