# gsholo

Note: This project was made in collaboration with Generative AI, specifically Claude Opus 5.5. It was used to refine the algorithm, advise architecture, and, in particular, to design the system that parses text inputs. 

Turns an ordinary image into two **manufacturable Fourier holograms**, computed with
the Gerchberg–Saxton (GS) algorithm. Lit by a collimated laser and viewed in the far
field (or the focal plane of a lens), each mask projects the image:

1. **Etched phase mask:** a glass substrate etched to L = 2^k depth levels by
   k binary photolithography steps.
2. **Binary film mask:** a black/clear pattern, made by photographing printed
   artwork onto B&W negative film. The negative is the mask.

![pipeline](docs/pipeline_diagram.png)

How the algorithm works, and why each design choice was made, is in
[DESIGN.md](DESIGN.md).

## Usage

```bash
python -m venv .venv
.venv/Scripts/activate              # Windows; source .venv/bin/activate elsewhere
pip install -e ".[test]"
python scripts/run.py               # after setting image=... at the bottom of run.py
pytest -q
```

Set the inputs in the `run(...)` call at the bottom of `scripts/run.py`, or import
`run` and call it yourself:

| argument | default | meaning |
|---|---|---|
| `image` | (required) | path to the input image |
| `N` | 512 | mask pixels per side |
| `levels` | 8 | etch levels L, a power of two (k = log₂L lithography steps) |
| `pitch` | 8e-6 (8 µm) | etched-mask pixel pitch [m] |
| `wavelength`, `n` | 532e-9, 1.46 | design wavelength [m]; substrate refractive index |
| `beam_radius` | `None` (uniform) | Gaussian beam 1/e² radius ÷ mask half-width, if the beam is not uniform |
| `seed`, `out` | 0, `outputs/<name>/` | random seed; output directory |

A 512 × 512 run takes about 20 s on a laptop CPU. Each run writes:

| file | what it is |
|---|---|
| `target.png` | the grayscale target, placed in its box with a dark border |
| `phase_levels.png` | etch level map, gray = level·255/(L−1) |
| `litho_step<j>_<depth>nm.png` | lithography mask for step j (white = etch) |
| `film_mask.png` | the finished film (white = clear), with an opaque border |
| `film_artwork.png` | what to photograph (the photographic inverse) |
| `far_field_phase.png`, `far_field_film.png` | simulated far field of each mask as manufactured |
| `fab.json` | settings, etch depths, physical sizes |

![example](docs/golden_dome_summary.png)

*Example: the Golden Dome, University of Notre Dame (photo: John Dillenbeck, CC0, via
Wikimedia Commons).*

## Making the masks

**Etched phase mask.** Etch step j to the depth in its filename, through the
corresponding `litho_step` mask, aligning every step to step 1. A full 2π delay is a
depth of λ/(n−1). The mask is N·pitch wide, and the image spans a full angle of
0.8·λ/pitch (both are in `fab.json`). Expand the beam to cover the whole mask.
L ≥ 4 is recommended: at L = 2 a mirrored twin overlaps the image.

**Film mask.**
1. Print `film_artwork.png` (or show it on a high-contrast screen in a dark room)
   and photograph it so the pattern fills the frame.
2. Develop as a negative. Fix fully in fresh fixer and wash thoroughly, so the
   laser or room light cannot change the film later.
3. The pitch on film is frame height ÷ pattern pixels across the frame: about
   50 µm for N = 512 on 35 mm film, well within film resolution.
4. Expect about 20% of the light in the image, a mirrored twin on the opposite
   side, and a bright spot in the center.

## Layout

```
gsholo/          the package: fft, target, gs, fab, reconstruct, viz
scripts/run.py   entry point: run(image, ...) and the settings to edit
tests/           acceptance tests
docs/            diagrams (LaTeX/TikZ sources and rendered PNGs)
```

Requires Python ≥ 3.10 with `numpy`, `matplotlib` and `pillow`.

## License

[MIT](LICENSE)
