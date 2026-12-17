# ============================================================================
# PROJECT CONTEXT (EOS-04 SAR semantic segmentation)
# Step 3 of 5: train the U-Net (ResNet-34 encoder, 4 SAR channels -> 7 classes)
#
# HOW IT TRAINS
#   * Samples: random 256 x 256 windows read straight from the memory-mapped stack.
#     Half the windows are centred on a pixel of a randomly chosen class, so the rare
#     classes (snow 0.5 %, bare 0.9 %, water 1.5 %) are seen often enough. Labels
#     outside the training blocks are set to 255, so no val/test label is ever used.
#   * Augmentation: flips and 90-degree rotations.
#   * Loss: class-weighted cross-entropy (weights = sqrt(median freq / freq)) + Dice.
#     Pixels with label 255 (layover, shadow, outside scene, other splits) are ignored.
#   * AdamW + one-cycle cosine schedule, mixed precision (RTX 3050 4 GB).
#   * After each epoch every validation block is predicted whole; the checkpoint with
#     the best validation mean IoU is kept.
#
# OUTPUT
#   Segmentation/data/03_training/best_model.pth, last_model.pth
#   Segmentation/results/03_training/history.csv, training_curves.png, train_config.json
#
# RUN (from D:\ISRO_14):
#   sar_env\Scripts\python Segmentation\scripts\03_train_unet.py              (full run)
#   sar_env\Scripts\python Segmentation\scripts\03_train_unet.py --smoke      (2-minute check)
# ============================================================================
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import config as C
from data_utils import load_split, open_stack, open_gt, split_blocks, gt_npy_path
from model import ResNet34UNet

CROP = 256


# --------------------------------------------------------------------------- data
def prepare_train_labels(split):
    """gt_train.npy: ground truth with every non-training pixel set to 255, plus a
    subsampled list of pixel coordinates per class for class-aware sampling."""
    p = C.STACK_DIR / "gt_train.npy"
    gt = open_gt()
    blocks = split_blocks(split, "train")
    if not p.exists():
        g = np.full(gt.shape, C.IGNORE, dtype=np.uint8)
        for y0, y1, x0, x1 in blocks:
            g[y0:y1, x0:x1] = gt[y0:y1, x0:x1]
        np.save(p, g)
        del g
    coords = {c: [] for c in range(C.NUM_CLASSES)}
    for y0, y1, x0, x1 in blocks:
        sub = np.asarray(gt[y0:y1:4, x0:x1:4])
        for c in range(C.NUM_CLASSES):
            yy, xx = np.nonzero(sub == c)
            coords[c].append(np.stack([yy * 4 + y0, xx * 4 + x0], 1).astype(np.int32))
    coords = {c: np.concatenate(v) for c, v in coords.items()}
    weights = np.array([(y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in blocks], dtype=float)
    return p, coords, np.array(blocks), weights / weights.sum()


class TrainWindows(Dataset):
    def __init__(self, gt_train_path, coords, blocks, block_w, length, class_frac=0.5):
        self.gt_path, self.coords, self.blocks, self.block_w = gt_train_path, coords, blocks, block_w
        self.length, self.class_frac = length, class_frac
        self.stack = self.gt = None

    def __len__(self):
        return self.length

    def _open(self):
        if self.stack is None:
            self.stack = open_stack()
            self.gt = np.load(self.gt_path, mmap_mode="r")

    def __getitem__(self, i):
        self._open()
        rng = np.random.default_rng()
        H, W = self.gt.shape
        if rng.random() < self.class_frac:
            c = rng.integers(C.NUM_CLASSES)
            cy, cx = self.coords[c][rng.integers(len(self.coords[c]))]
            cy += rng.integers(-96, 97)
            cx += rng.integers(-96, 97)
        else:
            y0, y1, x0, x1 = self.blocks[rng.choice(len(self.blocks), p=self.block_w)]
            cy, cx = rng.integers(y0, y1), rng.integers(x0, x1)
        y = int(np.clip(cy - CROP // 2, 0, H - CROP))
        x = int(np.clip(cx - CROP // 2, 0, W - CROP))
        img = np.asarray(self.stack[:, y:y + CROP, x:x + CROP], dtype=np.float32)
        lab = np.asarray(self.gt[y:y + CROP, x:x + CROP], dtype=np.int64)
        k = rng.integers(4)
        img, lab = np.rot90(img, k, (1, 2)), np.rot90(lab, k)
        if rng.random() < 0.5:
            img, lab = img[:, :, ::-1], lab[:, ::-1]
        return torch.from_numpy(img.copy()), torch.from_numpy(lab.copy())


# --------------------------------------------------------------------------- loss / metrics
def dice_loss(logits, target, eps=1.0):
    valid = target != C.IGNORE
    prob = logits.float().softmax(1) * valid.unsqueeze(1)
    oh = F.one_hot(target.clamp(max=C.NUM_CLASSES - 1), C.NUM_CLASSES).permute(0, 3, 1, 2)
    oh = oh * valid.unsqueeze(1)
    inter = (prob * oh).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    d = 1 - (2 * inter + eps) / (denom + eps)
    return d[present].mean() if present.any() else d.sum() * 0


def confusion(pred, target, n=C.NUM_CLASSES):
    m = target != C.IGNORE
    return np.bincount(n * target[m].astype(np.int64) + pred[m], minlength=n * n).reshape(n, n)


def scores(cm):
    tp = np.diag(cm).astype(float)
    iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    f1 = 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return {"oa": tp.sum() / max(cm.sum(), 1), "miou": iou.mean(), "mf1": f1.mean(),
            "iou": iou, "f1": f1}


@torch.no_grad()
def predict_window(model, stack, y0, y1, x0, x1, device):
    """Logits-argmax for one window, padded to a multiple of 32."""
    img = torch.from_numpy(np.asarray(stack[:, y0:y1, x0:x1], dtype=np.float32))[None]
    h, w = img.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    img = F.pad(img, (0, pw, 0, ph), mode="reflect" if min(h, w) > 32 else "constant")
    with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        out = model(img.to(device))
    return out[0, :, :h, :w].argmax(0).cpu().numpy().astype(np.int64)


def evaluate_blocks(model, split, name, device):
    model.eval()
    stack, gt = open_stack(), open_gt()
    cm = np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=np.int64)
    for y0, y1, x0, x1 in split_blocks(split, name):
        pred = predict_window(model, stack, y0, y1, x0, x1, device)
        cm += confusion(pred, np.asarray(gt[y0:y1, x0:x1]))
    return cm


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=250, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="2 epochs x 10 batches")
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.iters = 2, 10

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_res = C.RESULTS / "03_training"
    out_res.mkdir(parents=True, exist_ok=True)

    split = load_split()
    gt_npy_path()
    gt_train_path, coords, blocks, block_w = prepare_train_labels(split)
    print({C.CLASS_NAMES[c]: len(v) for c, v in coords.items()})

    freq = np.array([split["per_split"]["train"]["class_percent"][n] for n in C.CLASS_NAMES]) / 100
    cw = np.sqrt(np.median(freq) / freq)
    cw = cw / cw.mean()
    print("class weights", dict(zip(C.CLASS_NAMES, cw.round(2))))

    ds = TrainWindows(gt_train_path, coords, blocks, block_w, args.iters * args.batch)
    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                    persistent_workers=args.workers > 0, drop_last=True)

    model = ResNet34UNet(len(C.INPUT_CHANNELS), C.NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=args.iters, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ce_w = torch.tensor(cw, dtype=torch.float32, device=device)

    cfg = vars(args) | {"crop": CROP, "class_weights": cw.round(4).tolist(),
                        "classes": C.CLASS_NAMES, "channels": C.INPUT_CHANNELS,
                        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    (out_res / "train_config.json").write_text(json.dumps(cfg, indent=2))

    history, best = [], -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for img, lab in dl:
            img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(img)
                loss = F.cross_entropy(logits.float(), lab, weight=ce_w, ignore_index=C.IGNORE) \
                    + dice_loss(logits, lab)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        cm = evaluate_blocks(model, split, "val", device)
        s = scores(cm)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_oa": s["oa"],
               "val_miou": s["miou"], "val_mf1": s["mf1"], "lr": sched.get_last_lr()[0],
               "seconds": time.time() - t0}
        row |= {f"iou_{n}": v for n, v in zip(C.CLASS_NAMES, s["iou"])}
        history.append(row)
        flag = ""
        if s["miou"] > best:
            best = s["miou"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_miou": best,
                        "config": cfg}, C.MODEL_DIR / "best_model.pth")
            flag = "  * best"
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val OA {s['oa']:.4f}  "
              f"mIoU {s['miou']:.4f}  mF1 {s['mf1']:.4f}  ({row['seconds']:.0f}s){flag}", flush=True)
        pd.DataFrame(history).to_csv(out_res / "history.csv", index=False)
    torch.save({"model": model.state_dict(), "epoch": args.epochs, "config": cfg},
               C.MODEL_DIR / "last_model.pth")
    plot_curves(pd.DataFrame(history), out_res / "training_curves.png")
    print("best val mIoU", round(best, 4))


def plot_curves(h, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), dpi=130)
    ax[0].plot(h.epoch, h.train_loss)
    ax[0].set_title("training loss (CE + Dice)")
    ax[1].plot(h.epoch, h.val_oa, label="overall accuracy")
    ax[1].plot(h.epoch, h.val_miou, label="mean IoU")
    ax[1].plot(h.epoch, h.val_mf1, label="mean F1")
    ax[1].legend()
    ax[1].set_title("validation blocks")
    for n, col in zip(C.CLASS_NAMES, C.CLASS_COLORS):
        ax[2].plot(h.epoch, h[f"iou_{n}"], label=n, color=np.array(col) / 255)
    ax[2].legend(fontsize=7)
    ax[2].set_title("validation IoU per class")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
