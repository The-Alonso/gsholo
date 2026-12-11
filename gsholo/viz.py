"""Far-field images for viewing."""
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
    """Far-field intensity as a PNG (percentile-scaled, display gamma, inferno colormap)."""
    plt.imsave(path, _disp(I), cmap="inferno", vmin=0, vmax=1)
