"""Acceptance tests."""
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gsholo import fab
from gsholo.fft import fft2c, ifft2c
from gsholo.gs import amplitude_gs, gerchberg_saxton
from gsholo.reconstruct import propagate
from gsholo.target import illumination, place_offaxis, preprocess, signal_box

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(1234)


def test_fft_unitary():
    x = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    X = fft2c(x)
    assert np.isclose(np.linalg.norm(X), np.linalg.norm(x))
    assert np.allclose(ifft2c(X), x)


@pytest.mark.parametrize("radius", [None, 20.0])
def test_phase_gs_error_non_increasing(radius):
    A = illumination(64, radius)
    _, e = gerchberg_saxton(A, rng.uniform(size=(64, 64)), 100)
    assert np.all(e[1:] <= e[:-1] + 1e-9 * e[0])


def test_centering():
    N = 64
    A = illumination(N)
    I = np.zeros((N, N))
    I[N // 2, N // 2] = 1.0
    phi, _ = gerchberg_saxton(A, I, 20)
    for pad in (1, 2):
        R = propagate(A * np.exp(1j * phi), pad)
        assert np.unravel_index(np.argmax(R), R.shape) == (pad * N // 2, pad * N // 2)


def test_preprocess():
    a = np.full((40, 40), 230, np.uint8)       # mostly white, small dark square
    a[15:25, 15:25] = 20
    out = preprocess(Image.fromarray(a))
    assert out.min() >= 0 and out.max() <= 1
    assert out[20, 20] > 0.9 and out[2, 2] < 0.1  # inverted: square is light
    for color in ((10, 10, 10, 255), (240, 240, 240, 255)):  # dark / light logo, transparent bg
        rgba = np.zeros((32, 32, 4), np.uint8)
        rgba[8:24, 8:24] = color
        out = preprocess(Image.fromarray(rgba, "RGBA"))
        assert out[16, 16] > 0.9 and out[2, 2] < 0.1  # logo visible, as light on dark
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        flat = preprocess(Image.new("RGB", (16, 16), (0, 128, 255)))
    assert np.all(flat == 0) and any("flat" in str(x.message) for x in w)


def test_etch_levels_and_litho_steps():
    L, wl, n = 8, 532e-9, 1.46
    q, _ = fab.quantize_phase(rng.uniform(-np.pi, np.pi, (32, 32)), L)
    assert q.min() >= 0 and q.max() <= L - 1
    total = sum(m * d for m, d in fab.litho_steps(q, L, wl, n))
    assert np.allclose(total, fab.level_depths(L, wl, n)[q])
    for bad in (1, 3, 6):
        with pytest.raises(ValueError):
            fab.check_levels(bad)


def test_amplitude_mask_binary():
    N = 64
    I = np.zeros((N, N))
    I[28:36, 24:32] = 1.0
    I, W = place_offaxis(I, signal_box(N, 0.35), 0.25)
    t = amplitude_gs(illumination(N), np.sqrt(I), W, 40)
    assert set(np.unique(t)) <= {0.0, 1.0}
    film = fab.film_mask(t)
    assert film.shape == (N + 2 * 16, N + 2 * 16) and film[0].max() == 0  # opaque border
    art = fab.film_artwork(t)
    assert art.shape == tuple(s * fab.ARTWORK_SCALE for s in film.shape)
    assert np.array_equal(art[::fab.ARTWORK_SCALE, ::fab.ARTWORK_SCALE], 1 - film)


def test_cli_smoke(tmp_path):
    img = tmp_path / "t.png"
    a = np.zeros((40, 40), np.uint8)
    a[10:30, 15:25] = 255
    Image.fromarray(a).save(img)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), str(img),
                        "--N", "64", "--levels", "4", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ["target.png", "phase_levels.png", "film_mask.png", "film_artwork.png",
              "far_field_phase.png", "far_field_film.png", "summary.png", "metrics.json"]:
        assert (out / f).exists(), f
    assert len(list(out.glob("litho_step*_*nm.png"))) == 2
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), str(img),
                        "--levels", "6", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode != 0
