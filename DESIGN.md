# gsholo — Design

How gsholo turns an image into two holograms.

## 1. Problem Overview

A thin mask lit by a collimated laser produces, in the far field the Fourier transform of the light leaving it:

```
U = F{ A_in · m }        A_in: illumination,  
m: mask transmission
```

We want |U|² to look like the image. Only the brightness of U is specified; its phase
is up to us. Finding an m that both matches the image and **can actually be made** is the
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
by the beam's brightness, which leaves a pure phase mask.

After the loop, each pixel's phase is rounded to the nearest of L levels. Level q
is etched to depth h = (q/L)·λ/(n−1). Level index bit j says whether lithography
step j etches that pixel, to depth 2^j/L · λ/(n−1).

### Film mask

![amplitude GS](docs/gs_amplitude_diagram.png)

A mask that only blocks light has a real transmission, and the Fourier transform of a
real function is point-symmetric. So the far field always contains the image, a
mirrored twin, and a bright center spot (light that passes straight through):

![far-field regions](docs/gs_farfield_regions.png)

gsholo therefore places the image off-axis, in one corner window. Its twin ends up in
the opposite corner, and GS only enforces the target inside the window. At the mask,
the transmission is clipped to 0…1. After the loop it is thresholded to 50% clear
pixels.

### Target and check

- **Target:** the image is converted to linear grayscale, contrast-stretched (2nd–98th
  percentile), inverted if mostly bright, and placed in a box inside a dark border.
  The box side is 0.8·N for the phase mask and 0.35·N for the off-axis film mask.
- **Check:** each mask is simulated as manufactured (quantized or binary), with 2×
  zero padding so the speckle between samples is visible. Quality is the correlation
  with the original grayscale image.
  Efficiency is the fraction of light that lands in the box.

## 3. Design decisions

When making design decisions we left out options we felt would rarely be used. Each
choice was checked on 14 test images in 7 classes, for both mask types.

- We use plain grayscale and no other preprocessing. Thresholding and edge extraction
  never helped in tests. 
- We quantize the phase once, after GS. Quantizing inside the loop was no better.
- We place the film-mask image off-axis and threshold after GS. On-axis, the twin
  ends up overlayed over the orignal image.
- We start from a random guess.
- We design for the actual Gaussian beam, so the beam radius is an input.
- We invert the image automatically when it is mostly bright.
- We size the image at 0.8·N for the phase mask and 0.35·N for the film mask, which
  balances resolution against the dimmer far-field edges.

## 4. Known limitations

- **Speckle** is the main factor limiting quality, for every image and both masks.
- **L = 2** (one lithography step) shows a twin over the image. Use L ≥ 4.
- **The film mask** puts only ~20% of the light in the image. The rest goes to the
  twin, the center spot and scattered light.
- **The simulation is ideal:** etch-depth errors, film grain, pixel shape and higher
  diffraction orders are not modelled.
- **One wavelength** reproduces one brightness channel. There is no attempt to reconstruct colors. 

## 5. Future work

Ideas that could improve the results, roughly by expected payoff:

- **MRAF** (mixed-region amplitude freedom): enforce the target only inside the image.
- **Pixel-envelope compensation:** divide the target by the sinc² envelope before GS.
- **Fabrication-aware optimization** (machine learning through quantization).
- **Color**, with three wavelength-scaled holograms.