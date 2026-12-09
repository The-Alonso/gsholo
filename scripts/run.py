"""gsholo CLI: image in → etched phase mask + binary film mask out.

    python scripts/run.py photo.jpg                     # 8 etch levels, uniform beam
    python scripts/run.py photo.jpg --levels 4 --beam-radius 1.0

Writes to --out (default outputs/<image name>/):
    target.png                       grayscale target (after preprocessing, in its box)
    phase_levels.png                 etch level map, gray = level·255/(L−1)
    litho_step<j>_<depth>nm.png      lithography mask per step (white = etch)
    film_mask.png                    the finished film (white = clear)
    film_artwork.png                 what to photograph onto B&W negative film
    far_field_phase.png              simulated far field of the etched mask (summary panel)
    far_field_film.png               simulated far field of the film, zero order removed
    summary.png                      input → target → masks → simulated far fields
    metrics.json                     arguments, metrics, etch depths, physical sizes
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gsholo import fab, viz  # noqa: E402
from gsholo.gs import amplitude_gs, gerchberg_saxton  # noqa: E402
from gsholo.metrics import correlation, efficiency  # noqa: E402
from gsholo.reconstruct import PAD, propagate, remove_zero_order  # noqa: E402
from gsholo.target import illumination, load_target, place_offaxis  # noqa: E402

PHASE_ITERS, AMP_ITERS = 200, 400
PHASE_FILL = 0.8                  # image box side / N, phase mask (E7, see DESIGN.md)
AMP_FILL, AMP_OFFSET = 0.35, 0.25  # amplitude mask: box side and off-axis shift / N
DEFAULT_PITCH = 8e-6               # an assumption, not a fab value; the CLI says so


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("image")
    p.add_argument("--N", type=int, default=512, help="mask pixels per side")
    p.add_argument("--levels", type=int, default=8, help="etch levels L (power of two)")
    p.add_argument("--pitch", type=float, default=DEFAULT_PITCH, help="etched-mask pixel pitch [m]")
    p.add_argument("--wavelength", type=float, default=532e-9, help="design wavelength [m]")
    p.add_argument("--n", type=float, default=1.46, help="substrate refractive index")
    p.add_argument("--beam-radius", type=float, default=None,
                   help="Gaussian beam 1/e² radius as a fraction of the mask half-width "
                        "(omit for uniform illumination)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="output directory")
    a = p.parse_args(argv)
    try:
        fab.check_levels(a.levels)
    except ValueError as e:
        p.error(str(e))
    return a


def save_png(x, path):
    """Array in [0,1] → 8-bit grayscale PNG."""
    Image.fromarray(np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)).save(path)


def main(argv=None):
    a = parse_args(argv)
    out = Path(a.out) if a.out else Path("outputs") / Path(a.image).stem
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    original = Image.open(a.image)
    A = illumination(a.N, None if a.beam_radius is None else a.beam_radius * a.N / 2)

    # Etched phase mask: continuous GS, then quantize to L levels.
    I_p, box_p = load_target(original, a.N, PHASE_FILL)
    phi, _ = gerchberg_saxton(A, np.sqrt(I_p), PHASE_ITERS, a.seed)
    q, phi_q = fab.quantize_phase(phi, a.levels)
    I_phase = propagate(A * np.exp(1j * phi_q))

    # Binary film mask: off-axis target, continuous GS, threshold.
    I_a, box_a = load_target(original, a.N, AMP_FILL)
    I_a, box_a = place_offaxis(I_a, box_a, AMP_OFFSET)
    t = amplitude_gs(A, np.sqrt(I_a), box_a, AMP_ITERS, a.seed)
    I_amp_total = propagate(A * t)
    I_amp = propagate(remove_zero_order(A * t, A))

    save_png(I_p, out / "target.png")
    save_png(q / (a.levels - 1), out / "phase_levels.png")
    steps = []
    for j, (m, d) in enumerate(fab.litho_steps(q, a.levels, a.wavelength, a.n), 1):
        name = f"litho_step{j}_{d * 1e9:.0f}nm.png"
        save_png(m.astype(float), out / name)
        steps.append({"file": name, "depth_nm": d * 1e9})
    save_png(fab.film_mask(t), out / "film_mask.png")
    save_png(fab.film_artwork(t), out / "film_artwork.png")

    metrics = {
        "phase": {"correlation": correlation(I_phase, I_p, box_p, PAD),
                  "efficiency": efficiency(I_phase, box_p, PAD),
                  "levels": a.levels,
                  "level_depths_nm": (fab.level_depths(a.levels, a.wavelength, a.n) * 1e9).tolist(),
                  "litho_steps": steps,
                  "mask_size_mm": a.N * a.pitch * 1e3,
                  "far_field_full_angle_mrad": a.wavelength / a.pitch * 1e3,
                  "image_full_angle_mrad": PHASE_FILL * a.wavelength / a.pitch * 1e3},
        "amplitude": {"correlation": correlation(I_amp, I_a, box_a, PAD),
                      "efficiency": efficiency(I_amp_total, box_a, PAD)},
    }
    viz.save_far_field(I_phase, out / "far_field_phase.png")
    viz.save_far_field(I_amp, out / "far_field_film.png")
    viz.summary_figure(original.convert("RGBA"), I_p, q, a.levels, fab.film_mask(t),
                       I_phase, I_amp, metrics, out / "summary.png")
    metrics["runtime_s"] = time.perf_counter() - t0
    metrics["args"] = vars(a)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    p, m = metrics["phase"], metrics["amplitude"]
    print(f"{Path(a.image).name}: N={a.N} L={a.levels} | phase corr={p['correlation']:.3f} "
          f"eff={p['efficiency']:.2f} | film corr={m['correlation']:.3f} eff={m['efficiency']:.2f} "
          f"({metrics['runtime_s']:.1f}s) -> {out}")
    if a.pitch == DEFAULT_PITCH:
        print(f"note: physical sizes in metrics.json assume the default pitch "
              f"{DEFAULT_PITCH * 1e6:.0f} um; pass --pitch with your fab's pixel size")
    return metrics


if __name__ == "__main__":
    main()
