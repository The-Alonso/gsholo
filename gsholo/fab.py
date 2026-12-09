"""Fabrication outputs.

Etched phase mask (transmissive, in air), binary photolithography: etch depth for
phase φ is h = φ/(2π) · λ/(n−1). With L = 2^k levels, step j etches depth
2^j/L · λ/(n−1) wherever bit j of the level index is 1.

Binary amplitude mask, made on B&W negative film: the artwork is the photographic
inverse of the bordered mask, so the developed negative *is* the mask.
"""
import numpy as np

BORDER = 0.25        # opaque border on each side, as a fraction of N
ARTWORK_SCALE = 8    # integer pixel replication of the film artwork


def check_levels(levels):
    k = int(round(np.log2(levels))) if levels >= 2 else -1
    if k < 1 or 2**k != levels:
        raise ValueError(f"etch levels must be a power of two ≥ 2, got {levels}")
    return k


def quantize_phase(phi, levels):
    """φ → integer level q ∈ {0..L−1} and quantized phase q·2π/L."""
    q = np.round(np.mod(phi, 2 * np.pi) / (2 * np.pi) * levels).astype(int) % levels
    return q, q * 2 * np.pi / levels


def depth_2pi(wavelength, n):
    """Etch depth giving a full 2π phase delay."""
    return wavelength / (n - 1)


def level_depths(levels, wavelength, n):
    """Etch depth in metres of each level 0..L−1."""
    return np.arange(levels) / levels * depth_2pi(wavelength, n)


def litho_steps(q, levels, wavelength, n):
    """Binary masks for each lithography step: list of (mask, depth_m).
    Σ_j mask_j·depth_j equals the depth of level q."""
    d = depth_2pi(wavelength, n)
    return [(((q >> j) & 1).astype(bool), (2**j / levels) * d) for j in range(check_levels(levels))]


def film_mask(t):
    """Binary mask (1 = clear) inside an opaque border: what the finished film looks like."""
    return np.pad(t, int(round(BORDER * t.shape[0])))


def film_artwork(t):
    """What to photograph onto negative film: inverse of the bordered mask, upscaled by
    nearest-neighbour replication so display or printing cannot blur pixel edges."""
    return np.kron(1.0 - film_mask(t), np.ones((ARTWORK_SCALE, ARTWORK_SCALE)))
