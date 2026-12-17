# ============================================================================
# PROJECT CONTEXT (EOS-04 SAR semantic segmentation)
# Step 5 of 5: accuracy on held-out test blocks
#
# WHAT IS MEASURED
#   The full-scene prediction from step 4 is compared with the WorldCover ground truth
#   on the TEST blocks only (never seen in training or model selection). Layover,
#   shadow and outside pixels are excluded (label 255). Metrics: overall accuracy,
#   Cohen's kappa, per-class precision / recall / F1 / IoU, mean IoU and mean F1,
#   confusion matrix. Validation-block numbers are reported alongside.
#
#   Baseline for context: a per-pixel gradient-boosting classifier on the same 4 input
#   channels (no spatial context), trained on 400k training-block pixels. The gap
#   between it and the U-Net shows what the spatial context adds.
#
# OUTPUT  Segmentation/results/05_evaluation/
#   metrics.json, metrics_table.md, confusion_test.png, test_examples.png
#
# RUN (from D:\ISRO_14):  sar_env\Scripts\python Segmentation\scripts\05_evaluate.py
# ============================================================================
import json

import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

import config as C
from data_utils import load_split, open_stack, open_gt, split_blocks
from viz import colorize, legend_handles

K = C.NUM_CLASSES


def confusion_in_blocks(pred, gt, blocks):
    cm = np.zeros((K, K), dtype=np.int64)
    for y0, y1, x0, x1 in blocks:
        g = np.asarray(gt[y0:y1, x0:x1])
        p = pred[y0:y1, x0:x1]
        m = (g != C.IGNORE) & (p != C.IGNORE)
        cm += np.bincount(K * g[m].astype(np.int64) + p[m], minlength=K * K).reshape(K, K)
    return cm


def metrics(cm):
    tp = np.diag(cm).astype(float)
    gt_n, pr_n, n = cm.sum(1), cm.sum(0), cm.sum()
    prec = tp / np.maximum(pr_n, 1)
    rec = tp / np.maximum(gt_n, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    iou = tp / np.maximum(gt_n + pr_n - tp, 1)
    oa = tp.sum() / n
    pe = (gt_n * pr_n).sum() / n ** 2
    return {"overall_accuracy": oa, "kappa": (oa - pe) / (1 - pe), "mean_iou": iou.mean(),
            "mean_f1": f1.mean(), "pixels": int(n),
            "per_class": {C.CLASS_NAMES[k]: {"precision": prec[k], "recall": rec[k], "f1": f1[k],
                                             "iou": iou[k], "gt_pixels": int(gt_n[k])}
                          for k in range(K)}}


def pixel_baseline(split, stack, gt, rng):
    def sample(blocks, n_per_block):
        X, y = [], []
        for y0, y1, x0, x1 in blocks:
            g = np.asarray(gt[y0:y1, x0:x1])
            yy, xx = np.nonzero(g != C.IGNORE)
            if len(yy) == 0:
                continue
            sel = rng.choice(len(yy), size=min(n_per_block, len(yy)), replace=False)
            s = np.asarray(stack[:, y0:y1, x0:x1], dtype=np.float32)
            X.append(s[:, yy[sel], xx[sel]].T)
            y.append(g[yy[sel], xx[sel]])
        return np.concatenate(X), np.concatenate(y)

    tr = split_blocks(split, "train")
    Xtr, ytr = sample(tr, 400_000 // len(tr))
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         class_weight="balanced", random_state=C.SEED)
    clf.fit(Xtr, ytr)
    cm = np.zeros((K, K), dtype=np.int64)
    for blk in split_blocks(split, "test"):
        X, y = sample([blk], 150_000)
        p = clf.predict(X)
        cm += np.bincount(K * y.astype(np.int64) + p, minlength=K * K).reshape(K, K)
    return cm


def plot_confusion(cm, path, title):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7), dpi=140)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(K), C.CLASS_NAMES, rotation=40, ha="right")
    ax.set_yticks(range(K), C.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth (WorldCover)")
    ax.set_title(title + "\n(% of each true class, rows sum to 100)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_examples(pred, gt, stack, split, path, n=4, size=512, seed=C.SEED):
    """SAR false colour | ground truth | prediction for n windows inside test blocks,
    chosen to show as many classes as possible."""
    rng = np.random.default_rng(seed)
    cands = []
    for y0, y1, x0, x1 in split_blocks(split, "test"):
        for _ in range(20):
            if y1 - y0 < size or x1 - x0 < size:
                break
            y, x = rng.integers(y0, y1 - size + 1), rng.integers(x0, x1 - size + 1)
            g = np.asarray(gt[y:y + size, x:x + size])
            lab = g[g != C.IGNORE]
            if lab.size < 0.6 * g.size:
                continue
            share = np.bincount(lab, minlength=K) / lab.size
            cands.append(((share > 0.02).sum() + share[3:].sum() * 5, y, x))
    cands.sort(reverse=True)
    picked = []
    for c in cands:
        if all(abs(c[1] - p[1]) > size or abs(c[2] - p[2]) > size for p in picked):
            picked.append(c)
        if len(picked) == n:
            break
    fig, ax = plt.subplots(len(picked), 3, figsize=(12, 4 * len(picked)), dpi=110)
    for r, (_, y, x) in enumerate(picked):
        s = np.asarray(stack[:3, y:y + size, x:x + size], dtype=np.float32)
        rgb = np.clip((np.moveaxis(s, 0, -1) + 2.5) / 5, 0, 1)
        g = np.asarray(gt[y:y + size, x:x + size])
        p = pred[y:y + size, x:x + size].copy()
        p[g == C.IGNORE] = C.IGNORE      # layover / shadow: no SAR signal, not shown
        for a, im, t in zip(ax[r], (rgb, colorize(g), colorize(p)),
                            ("SAR: R=HH, G=HV, B=HH-HV", "ground truth (WorldCover)",
                             "U-Net prediction")):
            a.imshow(im, interpolation="nearest")
            a.set_title(f"{t}   [row {y}, col {x}]" if t.startswith("SAR") else t, fontsize=9)
            a.axis("off")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=K, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fmt_table(results):
    rows = ["| Model | Split | OA | Kappa | mIoU | mF1 |", "|---|---|---:|---:|---:|---:|"]
    for name, m in results.items():
        model, sp = name.split("@")
        rows.append(f"| {model} | {sp} | {m['overall_accuracy']:.3f} | {m['kappa']:.3f} | "
                    f"{m['mean_iou']:.3f} | {m['mean_f1']:.3f} |")
    m = results["U-Net@test"]
    b = results["Pixel GBM baseline@test"]
    rows += ["", "Per class, test blocks:", "",
             "| Class | GT pixels | U-Net precision | U-Net recall | U-Net F1 | U-Net IoU | baseline IoU |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for n in C.CLASS_NAMES:
        c = m["per_class"][n]
        rows.append(f"| {n} | {c['gt_pixels']:,} | {c['precision']:.3f} | {c['recall']:.3f} | "
                    f"{c['f1']:.3f} | {c['iou']:.3f} | {b['per_class'][n]['iou']:.3f} |")
    return "\n".join(rows)


def main():
    out = C.RESULTS / "05_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    split = load_split()
    gt, stack = open_gt(), open_stack()
    with rasterio.open(C.PRED_DIR / "landcover_segmentation.tif") as s:
        pred = s.read(1)

    results, cms = {}, {}
    for sp in ("val", "test"):
        cms[sp] = confusion_in_blocks(pred, gt, split_blocks(split, sp))
        results[f"U-Net@{sp}"] = metrics(cms[sp])
    print("training pixel baseline ...", flush=True)
    cms["baseline_test"] = pixel_baseline(split, stack, gt, np.random.default_rng(C.SEED))
    results["Pixel GBM baseline@test"] = metrics(cms["baseline_test"])

    def to_py(o):
        if isinstance(o, dict):
            return {k: to_py(v) for k, v in o.items()}
        return float(o) if isinstance(o, (np.floating, float)) else o
    (out / "metrics.json").write_text(json.dumps(
        {"results": to_py(results), "confusion_matrices": {k: v.tolist() for k, v in cms.items()},
         "class_order": C.CLASS_NAMES}, indent=2))
    table = fmt_table(results)
    (out / "metrics_table.md").write_text(table + "\n")
    print(table)

    plot_confusion(cms["test"], out / "confusion_test.png", "U-Net, test blocks")
    plot_confusion(cms["baseline_test"], out / "confusion_test_pixel_baseline.png",
                   "Per-pixel gradient boosting baseline, test blocks")
    plot_examples(pred, gt, stack, split, out / "test_examples.png")


if __name__ == "__main__":
    main()
