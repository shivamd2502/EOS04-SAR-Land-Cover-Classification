"""Loading the input stack / ground truth and enumerating the blocks of each split."""
import json

import numpy as np
import rasterio

import config as C


def load_split():
    return json.loads((C.STACK_DIR / "split.json").read_text())


def gt_npy_path():
    """Ground truth as a .npy file so DataLoader workers can memory-map it."""
    p = C.STACK_DIR / "gt.npy"
    if not p.exists():
        with rasterio.open(C.GT_DIR / "gt_mask.tif") as g:
            np.save(p, g.read(1))
    return p


def open_stack():
    return np.load(C.STACK_DIR / "stack.npy", mmap_mode="r")


def open_gt():
    return np.load(gt_npy_path(), mmap_mode="r")


def split_blocks(split, name):
    """[(y0, y1, x0, x1), ...] pixel windows of every block assigned to `name`."""
    s = split["split_names"].index(name)
    by, bx = split["grid"]
    H, W = split["shape"]
    B = split["block"]
    out = []
    for b, a in enumerate(split["assign"]):
        if a == s:
            i, j = divmod(b, bx)
            out.append((i * B, min((i + 1) * B, H), j * B, min((j + 1) * B, W)))
    return out


def split_pixel_mask(split, name):
    H, W = split["shape"]
    m = np.zeros((H, W), dtype=bool)
    for y0, y1, x0, x1 in split_blocks(split, name):
        m[y0:y1, x0:x1] = True
    return m
