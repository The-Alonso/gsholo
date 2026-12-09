"""Summary figure: input → target → masks → reconstructions."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GAMMA = 0.5  # display gamma for intensities (visibility only)


def _disp(I, pct=99.5):
    """Scale to the pct-th percentile (isolated speckle peaks don't darken the view),
    clip, apply display gamma."""
    m = np.percentile(I, pct)
    return np.clip(I / m, 0, 1) ** GAMMA if m > 0 else I


def save_far_field(I, path):
    """One far-field panel of the summary as its own PNG (same scaling and colormap)."""
    plt.imsave(path, _disp(I), cmap="inferno", vmin=0, vmax=1)


def summary_figure(original, I_target, q, levels, film, I_phase, I_amp, metrics, path):
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.5))
    a = ax.ravel()
    a[0].imshow(original)
    a[0].set_title("input")
    a[1].imshow(I_target, cmap="gray", vmin=0, vmax=1)
    a[1].set_title("target (grayscale)")
    a[2].imshow(q, cmap="twilight", vmin=0, vmax=levels, interpolation="nearest")
    a[2].set_title(f"etched phase mask: {levels} levels")
    a[3].imshow(film, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    a[3].set_title("film mask (white = clear)")
    p, m = metrics["phase"], metrics["amplitude"]
    a[4].imshow(_disp(I_phase), cmap="inferno")
    a[4].set_title(f"phase mask far field (γ={GAMMA})\n"
                   f"corr={p['correlation']:.3f}  eff={p['efficiency']:.2f}")
    a[5].imshow(_disp(I_amp), cmap="inferno")
    a[5].set_title(f"film mask far field, zero order removed (γ={GAMMA})\n"
                   f"corr={m['correlation']:.3f}  eff={m['efficiency']:.2f}")
    for x in a:
        x.set_xticks([])
        x.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
