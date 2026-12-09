# gsholo — Design

How gsholo turns an image into two holograms, and the evidence behind each choice.

## 1. The problem

A thin mask lit by a collimated laser produces, in the far field (or the focal plane
of a lens), the Fourier transform of the light leaving it:

```
U = F{ A_in · m }        A_in: illumination,  m: mask transmission
```

We want |U|² to look like the image. Only the brightness of U is specified; its phase
is free. Finding an m that both matches the image and **can actually be made** is the
problem. gsholo makes two kinds of mask:

| | etched phase mask | binary film mask |
|---|---|---|
| what it changes | the phase of the light (\|m\| = 1) | how much light passes (m ∈ {0, 1}) |
| how it is made | k lithography steps → L = 2^k depths | photograph artwork onto B&W film |
| light in the image | 80–94% | about 20% |

## 2. Gerchberg–Saxton

GS starts from a random guess and goes back and forth between the mask and the far
field. In each plane it keeps what it has (the phase) and replaces what it knows
(the brightness).

![basic idea](docs/gs_basic_idea.png)

### Phase mask

![phase GS](docs/gs_phase_diagram.png)

In the far field the brightness is replaced by the target. At the mask it is replaced
by the beam's brightness, which leaves a pure phase mask. With a unitary FFT this
alternating projection never increases the far-field error. The test suite checks
this, and it is the main correctness test of the implementation.

After the loop, each pixel's phase is rounded to the nearest of L levels. Level q
is etched to depth h = (q/L)·λ/(n−1). Level index bit j says whether lithography
step j etches that pixel, to depth 2^j/L · λ/(n−1).

### Film mask

![amplitude GS](docs/gs_amplitude_diagram.png)

A mask that only blocks light has a real transmission, and the Fourier transform of a
real function is point-symmetric. So the far field always contains the image, a
mirrored **twin**, and a bright **center spot** (light that passes straight through):

![far-field regions](docs/gs_farfield_regions.png)

gsholo therefore places the image off-axis, in one corner window. Its twin lands in
the opposite corner, and GS only enforces the target inside the window. At the mask,
the transmission is clipped to 0…1. After the loop it is thresholded to 50% clear
pixels.

### Target and check

- **Target:** the image is converted to linear grayscale, contrast-stretched (2nd–98th
  percentile), inverted if mostly bright, and placed in a box inside a dark border.
  The box side is 0.8·N for the phase mask and 0.35·N for the off-axis film mask.
- **Check:** each mask is simulated **as manufactured** (quantized or binary), with 2×
  zero padding so the speckle between samples is visible. Quality is the correlation
  with the original grayscale image (blurred by one pixel, inside the image box).
  Efficiency is the fraction of light that lands in the box.
- The propagator was cross-checked against the independent `diffractsim` package
  (correlation 1.0000).

## 3. Design decisions

The guiding rule: an option exists only if some realistic input needs a different
setting. Each choice below was settled by an experiment, with the decision rule
fixed before running it. The experiments used 14 test images in 7 classes (shapes,
text, logos, line art, smooth gradients, portraits, natural scenes), both mask types
and several random seeds, scoring the as-manufactured masks. (Numbering follows the
original experiment log; E2 was dropped.)

| | Question | Chosen | Alternatives tested | Result |
|---|---|---|---|---|
| E1 | Preprocess the image? | grayscale only | black/white threshold, edge extraction | Grayscale best or tied in 7/7 classes for both masks. Thresholding lost on portraits (0.91 vs 0.99) and changed nothing on binary images. Edges lost every class. Speckle, not gray levels, limits quality. |
| E3 | When to quantize the phase? | once, after GS | inside the loop; staged | Rounding after GS best or tied everywhere. L ≥ 4 is within 0.003 of continuous phase (0.99). L = 2 drops to 0.73–0.84 (twin overlap). |
| E4 | How to encode the film mask? | off-axis, threshold after GS | on-axis; binarize from the start; staged | Off-axis won 7/7 classes (0.95–0.99 vs 0.74–0.86): on-axis, the twin lands on the image. |
| E5 | Initial guess; beam shape | random guess; Gaussian beam as an input | lens-like (quadratic) guess; ignoring the beam profile | The quadratic guess beat random in 0/7 classes, so it was removed. Designing for a Gaussian beam beat ignoring it in 7/7 classes for the phase mask, so the beam radius stays an input. A beam much smaller than the mask hurts the film mask even when designed for, so expand the beam. |
| E6 | Invert the image? | automatically, if mostly bright | never; manual choice | The rule picked the better hologram in 14/14 images for both masks: the version with the smaller bright area always wins. |
| E7 | How big should the image be? | 0.8·N (phase), 0.35·N (film) | 0.3–1.0·N; 0.2–0.48·N | Larger images gain resolution, but square pixels dim the edges of the far field (sinc² envelope). 0.8 was near-best in 7/7 classes; 0.35 in 6/7. |

## 4. Known limitations

- **Speckle** is the main factor limiting quality, for every image and both masks.
- **L = 2** (one lithography step) shows a twin over the image. Use L ≥ 4.
- **The film mask** puts only ~20% of the light in the image. The rest goes to the
  twin, the center spot and scattered light.
- **The simulation is ideal:** etch-depth errors, film grain, pixel shape and higher
  diffraction orders are not modelled.
- **One wavelength** reproduces one brightness channel: colors are lost.

## 5. Future work

Ideas that could improve the results, roughly by expected payoff:

- **MRAF** (mixed-region amplitude freedom): enforce the target only inside the image
  and leave the rest free, a large uniformity gain for a few lines of code.
- **Speckle averaging** over several masks with different seeds.
- **Off-axis 2-level phase masks**, to make the one-step mask usable.
- **Pixel-envelope compensation:** divide the target by the sinc² envelope before GS.
- **Fabrication-aware optimization** (gradient descent through quantization).
- **Fresnel propagation**, removing the need for a lens or a distant screen.
- **Color**, with three wavelength-scaled holograms.

## 6. Tests

`pytest` checks that the FFT is unitary, the phase GS error never increases, a
single-pixel target reconstructs at the center, preprocessing handles RGBA, flat and
bright images, the lithography steps sum to the depth map, the film mask is strictly
binary, and a small end-to-end run writes every output file.
