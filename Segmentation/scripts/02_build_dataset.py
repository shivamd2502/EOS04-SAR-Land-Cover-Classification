# ============================================================================
# PROJECT CONTEXT (EOS-04 SAR semantic segmentation)
# Step 2 of 5: model input stack and spatial train/val/test split
#
# WHY THIS STEP
#   * Input: 4 channels per 18 m pixel, all from the calibrated EOS-04 L2B product:
#       HH sigma0 (dB), HV sigma0 (dB), HH-HV (dB, the polarisation ratio) and the
#       local incidence angle (deg). LIA tells the network how the slope faces the radar,
#       which changes backscatter strongly in this mountainous scene.
#     The stack is stored once as a normalised float16 .npy memory map, so training
#     can read random windows without loading the 10201 x 10301 scene into RAM.
#   * Split: random patch splits leak information (overlapping or touching patches end
#     up in train and test). The scene is cut into 1024 px (18.4 km) blocks and whole
#     blocks go to train / val / test (70 / 15 / 15 % of labelled pixels). Out of 5000
#     random assignments, the one whose val and test class shares are closest to the
#     scene's shares is kept, so the rare classes (snow, bare, water) appear in all three.
#   * Normalisation mean/std come from training blocks only.
#
# OUTPUT
#   Segmentation/data/02_input_stack/stack.npy   (4, H, W) float16, normalised, NaN -> 0
#   Segmentation/data/02_input_stack/split.json  block size, block -> split, norm stats
#   Segmentation/results/02_dataset/  split map + per-split class table
#
# RUN (from D:\ISRO_14):  sar_env\Scripts\python Segmentation\scripts\02_build_dataset.py
# ============================================================================
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from viz import colorize, legend_handles

N_TRIALS = 5000
MIN_LABELLED_FRACTION = 0.10   # blocks with fewer labelled pixels are not used at all


def read_band(path):
    with rasterio.open(path) as s:
        a = s.read(1).astype(np.float32)
        if s.nodata is not None and not np.isnan(s.nodata):
            a[a == s.nodata] = np.nan
    return a


def block_grid(h, w):
    return int(np.ceil(h / C.BLOCK)), int(np.ceil(w / C.BLOCK))


def choose_split(counts, rng):
    """counts: (n_blocks, n_classes) labelled pixels. Returns array of 0/1/2 per block."""
    total = counts.sum(0)
    share = total / total.sum()
    fr = np.array([C.SPLIT_FRACTIONS[k] for k in ("train", "val", "test")])
    best, best_score = None, np.inf
    for _ in range(N_TRIALS):
        order = rng.permutation(len(counts))
        cum = np.cumsum(counts[order].sum(1)) / counts.sum()
        assign = np.empty(len(counts), dtype=int)
        assign[order] = np.where(cum <= fr[0], 0, np.where(cum <= fr[0] + fr[1], 1, 2))
        score = 0.0
        for s in (1, 2):
            c = counts[assign == s].sum(0)
            if c.sum() == 0 or (c == 0).any():
                score = np.inf
                break
            score = max(score, np.max(np.abs(c / c.sum() - share) / share))
        if score < best_score:
            best, best_score = assign, score
    return best, best_score


def main():
    C.STACK_DIR.mkdir(parents=True, exist_ok=True)
    out_res = C.RESULTS / "02_dataset"
    out_res.mkdir(parents=True, exist_ok=True)

    with rasterio.open(C.GT_DIR / "gt_mask.tif") as g:
        gt = g.read(1)
    H, W = gt.shape
    by, bx = block_grid(H, W)

    # --- spatial split ------------------------------------------------------------
    counts = np.zeros((by * bx, C.NUM_CLASSES), dtype=np.int64)
    for i in range(by):
        for j in range(bx):
            blk = gt[i * C.BLOCK:(i + 1) * C.BLOCK, j * C.BLOCK:(j + 1) * C.BLOCK]
            counts[i * bx + j] = np.bincount(blk[blk != C.IGNORE], minlength=C.NUM_CLASSES)
    usable = counts.sum(1) >= MIN_LABELLED_FRACTION * C.BLOCK * C.BLOCK
    idx = np.flatnonzero(usable)
    assign_u, score = choose_split(counts[idx], np.random.default_rng(C.SEED))
    assign = np.full(by * bx, -1)
    assign[idx] = assign_u
    names = ["train", "val", "test"]
    print(f"{usable.sum()} usable blocks of {by * bx}; worst relative class-share "
          f"deviation in val/test = {score:.2f}")

    table = {}
    for s, name in enumerate(names):
        c = counts[assign == s].sum(0)
        table[name] = {"blocks": int((assign == s).sum()), "labelled_pixels": int(c.sum()),
                       "class_percent": {C.CLASS_NAMES[k]: round(100 * c[k] / c.sum(), 2)
                                         for k in range(C.NUM_CLASSES)}}
    print(json.dumps(table, indent=1))

    # --- input stack ----------------------------------------------------------------
    hh = read_band(C.SAR_FILES["HH_sigma0_dB"])
    hv = read_band(C.SAR_FILES["HV_sigma0_dB"])
    lia = read_band(C.SAR_FILES["LIA_deg"])
    train_px = np.zeros((H, W), dtype=bool)
    for b in np.flatnonzero(assign == 0):
        i, j = divmod(b, bx)
        train_px[i * C.BLOCK:(i + 1) * C.BLOCK, j * C.BLOCK:(j + 1) * C.BLOCK] = True
    train_px &= gt != C.IGNORE
    sample = np.flatnonzero(train_px.ravel())
    sample = np.random.default_rng(C.SEED).choice(sample, size=min(5_000_000, sample.size),
                                                  replace=False)
    del train_px

    stack = np.lib.format.open_memmap(C.STACK_DIR / "stack.npy", mode="w+",
                                      dtype=np.float16, shape=(4, H, W))
    stats = {}
    for ch, name in enumerate(C.INPUT_CHANNELS):
        if name == "HH_minus_HV_dB":
            band = hh - hv
        else:
            band = {"HH_sigma0_dB": hh, "HV_sigma0_dB": hv, "LIA_deg": lia}[name]
        v = band.ravel()[sample]
        v = v[np.isfinite(v)]
        mean, std = float(v.mean()), float(v.std())
        stats[name] = {"mean": mean, "std": std}
        z = (band - mean) / std
        np.clip(z, -5, 5, out=z)
        z[~np.isfinite(z)] = 0
        stack[ch] = z.astype(np.float16)
        print(f"{name:16s} mean {mean:8.3f}  std {std:7.3f}")
        del z
    stack.flush()
    del stack, hh, hv, lia

    split = {"block": C.BLOCK, "grid": [by, bx], "shape": [H, W],
             "assign": assign.tolist(), "split_names": names,
             "selection_score": float(score), "norm": stats,
             "channels": C.INPUT_CHANNELS, "per_split": table}
    (C.STACK_DIR / "split.json").write_text(json.dumps(split))
    (out_res / "split_summary.json").write_text(json.dumps(
        {k: v for k, v in split.items() if k != "assign"}, indent=2))

    # --- split map --------------------------------------------------------------------
    step = 6
    fig, ax = plt.subplots(figsize=(11, 10), dpi=130)
    ax.imshow(colorize(gt[::step, ::step]), interpolation="nearest")
    col = {0: "white", 1: "yellow", 2: "cyan"}
    for b, s in enumerate(assign):
        if s < 0:
            continue
        i, j = divmod(b, bx)
        x0, y0 = j * C.BLOCK / step, i * C.BLOCK / step
        ax.add_patch(plt.Rectangle((x0, y0), C.BLOCK / step, C.BLOCK / step, fill=False,
                                   ec=col[s], lw=1.5 if s else 0.5))
        if s:
            ax.text(x0 + 8, y0 + 25, names[s], color=col[s], fontsize=7, weight="bold")
    ax.set_title("Spatial split: 1024 px blocks (white train, yellow val, cyan test)")
    ax.legend(handles=legend_handles(), loc="lower left", fontsize=7)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_res / "split_map.png")
    print("done")


if __name__ == "__main__":
    main()
