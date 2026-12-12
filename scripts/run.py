"""gsholo: image in → etched phase mask + binary film mask out.

Edit the settings at the bottom of this file and run it:

    python scripts/run.py

or call run() from your own code:

    from run import run
    run("photo.jpg", levels=4, beam_radius=1.0)

Writes to out (default outputs/<image name>/):
    target.png                       grayscale target (after preprocessing, in its box)
    phase_levels.png                 etch level map, gray = level·255/(L−1)
    litho_step<j>_<depth>nm.png      lithography mask per step (white = etch)
    film_mask.png                    the finished film (white = clear)
    film_artwork.png                 what to photograph onto B&W negative film
    far_field_phase.png              simulated far field of the etched mask
    far_field_film.png               simulated far field of the film, zero order removed
    fab.json                         settings, etch depths, physical sizes
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsholo import fab, viz  # noqa: E402
from gsholo.gs import amplitude_gs, gerchberg_saxton  # noqa: E402
from gsholo.reconstruct import propagate, remove_zero_order  # noqa: E402
from gsholo.target import illumination, load_target, place_offaxis  # noqa: E402

PHASE_ITERS, AMP_ITERS = 200, 400
PHASE_FILL = 0.8                  # image box side / N, phase mask (E7, see DESIGN.md)
AMP_FILL, AMP_OFFSET = 0.35, 0.25  # amplitude mask: box side and off-axis shift / N
DEFAULT_PITCH = 8e-6               # an assumption, not a fab value


def save_png(x, path):
    """Array in [0,1] → 8-bit grayscale PNG."""
    Image.fromarray(np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)).save(path)


def run(image, N=512, levels=8, pitch=DEFAULT_PITCH, wavelength=532e-9, n=1.46,
        beam_radius=None, seed=0, out=None):
    """Compute both masks for one image and write them to disk.

    image        path to the input image
    N            mask pixels per side
    levels       etch levels L (power of two)
    pitch        etched-mask pixel pitch [m]
    wavelength   design wavelength [m]
    n            substrate refractive index
    beam_radius  Gaussian beam 1/e² radius as a fraction of the mask half-width
                 (None for uniform illumination)
    seed         random seed
    out          output directory (default outputs/<image name>/)

    Returns the dict written to fab.json.
    """
    fab.check_levels(levels)
    settings = dict(image=str(image), N=N, levels=levels, pitch=pitch, wavelength=wavelength,
                    n=n, beam_radius=beam_radius, seed=seed, out=None if out is None else str(out))
    out = Path(out) if out else Path("outputs") / Path(image).stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    original = Image.open(image)
    A = illumination(N, None if beam_radius is None else beam_radius * N / 2)

    # Etched phase mask: continuous GS, then quantize to L levels.
    I_p, _ = load_target(original, N, PHASE_FILL)
    phi, _ = gerchberg_saxton(A, np.sqrt(I_p), PHASE_ITERS, seed)
    q, phi_q = fab.quantize_phase(phi, levels)
    I_phase = propagate(A * np.exp(1j * phi_q))

    # Binary film mask: off-axis target, continuous GS, threshold.
    I_a, box_a = load_target(original, N, AMP_FILL)
    I_a, box_a = place_offaxis(I_a, box_a, AMP_OFFSET)
    t = amplitude_gs(A, np.sqrt(I_a), box_a, AMP_ITERS, seed)
    I_amp = propagate(remove_zero_order(A * t, A))

    save_png(I_p, out / "target.png")
    save_png(q / (levels - 1), out / "phase_levels.png")
    steps = []
    for j, (m, d) in enumerate(fab.litho_steps(q, levels, wavelength, n), 1):
        name = f"litho_step{j}_{d * 1e9:.0f}nm.png"
        save_png(m.astype(float), out / name)
        steps.append({"file": name, "depth_nm": d * 1e9})
    save_png(fab.film_mask(t), out / "film_mask.png")
    save_png(fab.film_artwork(t), out / "film_artwork.png")

    viz.save_far_field(I_phase, out / "far_field_phase.png")
    viz.save_far_field(I_amp, out / "far_field_film.png")

    info = {
        "args": settings,
        "level_depths_nm": (fab.level_depths(levels, wavelength, n) * 1e9).tolist(),
        "litho_steps": steps,
        "mask_size_mm": N * pitch * 1e3,
        "far_field_full_angle_mrad": wavelength / pitch * 1e3,
        "image_full_angle_mrad": PHASE_FILL * wavelength / pitch * 1e3,
    }
    (out / "fab.json").write_text(json.dumps(info, indent=2))

    mask_mm = round(info["mask_size_mm"], 2)
    image_mrad = round(info["image_full_angle_mrad"], 1)
    elapsed_s = round(time.perf_counter() - t0, 1)
    print(Path(image).name + ": N=" + str(N) + " L=" + str(levels)
          + " | mask " + str(mask_mm) + " mm, image " + str(image_mrad) + " mrad"
          + " (" + str(elapsed_s) + "s) -> " + str(out))
    if pitch == DEFAULT_PITCH:
        pitch_um = round(DEFAULT_PITCH * 1e6)
        print("note: physical sizes assume the default pitch " + str(pitch_um)
              + " um; set pitch to your fab's pixel size")
    return info


if __name__ == "__main__":
    # ---- settings: edit these, then run this file ----
    run(
        image="photo.jpg",
        N=512,              # mask pixels per side
        levels=8,           # etch levels L (power of two)
        pitch=8e-6,         # etched-mask pixel pitch [m]
        wavelength=532e-9,  # design wavelength [m]
        n=1.46,             # substrate refractive index
        beam_radius=None,   # Gaussian 1/e² radius ÷ mask half-width; None = uniform beam
        seed=0,
        out=None,           # None → outputs/<image name>/
    )
