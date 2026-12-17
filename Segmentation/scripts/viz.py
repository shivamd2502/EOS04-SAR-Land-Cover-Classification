"""Small plotting helpers shared by the segmentation scripts."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config as C


def colorize(mask: np.ndarray) -> np.ndarray:
    """Class-id mask (255 = ignore) -> RGB uint8 image; ignored pixels are black."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    for i, col in enumerate(C.CLASS_COLORS):
        lut[i] = col
    return lut[mask]


def legend_handles():
    return [Patch(color=np.array(c) / 255, label=n) for n, c in zip(C.CLASS_NAMES, C.CLASS_COLORS)]


def save_class_map_png(mask, path, title="", step=None, max_px=2000):
    """Save a downsampled (nearest) colour map of a full-scene mask with a legend."""
    step = step or max(1, int(np.ceil(max(mask.shape) / max_px)))
    small = mask[::step, ::step]
    fig, ax = plt.subplots(figsize=(11, 10), dpi=150)
    ax.imshow(colorize(small), interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    ax.legend(handles=legend_handles(), loc="lower left", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
