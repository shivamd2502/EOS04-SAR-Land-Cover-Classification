# ============================================================================
# PROJECT CONTEXT (EOS-04 SAR semantic segmentation)
# Step 4 of 5: full-scene inference -> georeferenced land-cover GeoTIFF
#
# HOW
#   The whole 10201 x 10301 scene is predicted in 512 px tiles; only the central
#   384 px of each tile is kept (64 px context margin on every side), so there are no
#   seams at tile borders. Optional test-time augmentation (--tta) averages the softmax
#   over the 4 flip combinations.
#
# OUTPUT (Segmentation/data/05_scene_prediction/, open in QGIS)
#   landcover_segmentation.tif         class id for every imaged pixel (255 = outside scene)
#   landcover_segmentation_reliable.tif  same, layover/shadow pixels set to 255
#   confidence.tif                     max softmax probability x 100 (uint8)
#   Segmentation/results/04_scene_prediction/  PNG previews
#
# RUN (from D:\ISRO_14):  sar_env\Scripts\python Segmentation\scripts\04_predict_scene.py --tta
# ============================================================================
import argparse

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

import config as C
from data_utils import open_stack
from model import ResNet34UNet
from viz import save_class_map_png

TILE, MARGIN = 512, 64
CORE = TILE - 2 * MARGIN


def load_model(device, name="best_model.pth"):
    ck = torch.load(C.MODEL_DIR / name, map_location=device, weights_only=False)
    m = ResNet34UNet(len(C.INPUT_CHANNELS), C.NUM_CLASSES, pretrained=False).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    print(f"loaded {name}: epoch {ck['epoch']}, val mIoU {ck.get('val_miou', float('nan')):.4f}")
    return m


@torch.no_grad()
def predict_probs(model, x, tta):
    """x: (B, C, H, W) on device -> softmax (B, K, H, W) float32."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
        p = model(x).float().softmax(1)
        if tta:
            for dims in ([3], [2], [2, 3]):
                p += model(x.flip(dims)).float().softmax(1).flip(dims)
            p /= 4
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    stack = open_stack()
    _, H, W = stack.shape
    pred = np.full((H, W), C.IGNORE, dtype=np.uint8)
    conf = np.zeros((H, W), dtype=np.uint8)

    # tile origins of the kept core regions
    origins = [(y, x) for y in range(0, H, CORE) for x in range(0, W, CORE)]
    for b in range(0, len(origins), args.batch):
        batch, metas = [], []
        for y, x in origins[b:b + args.batch]:
            y0, x0 = y - MARGIN, x - MARGIN
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + TILE, H), min(x0 + TILE, W)
            tile = np.zeros((stack.shape[0], TILE, TILE), dtype=np.float32)
            tile[:, ys - y0:ye - y0, xs - x0:xe - x0] = stack[:, ys:ye, xs:xe]
            batch.append(tile)
            metas.append((y, x))
        p = predict_probs(model, torch.from_numpy(np.stack(batch)).to(device), args.tta)
        mx, am = p.max(1)
        am, mx = am.cpu().numpy().astype(np.uint8), (mx * 100).round().cpu().numpy().astype(np.uint8)
        for k, (y, x) in enumerate(metas):
            h, w = min(CORE, H - y), min(CORE, W - x)
            pred[y:y + h, x:x + w] = am[k, MARGIN:MARGIN + h, MARGIN:MARGIN + w]
            conf[y:y + h, x:x + w] = mx[k, MARGIN:MARGIN + h, MARGIN:MARGIN + w]
        if (b // args.batch) % 50 == 0:
            print(f"tile {b}/{len(origins)}", flush=True)

    with rasterio.open(C.ISRO_MASK) as m:
        isro = m.read(1)
        profile = m.profile
    pred[isro == 0] = C.IGNORE
    conf[isro == 0] = 0
    reliable = pred.copy()
    reliable[isro != 128] = C.IGNORE

    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    prof = profile.copy()
    prof.update(dtype="uint8", count=1, nodata=C.IGNORE, compress="deflate", tiled=True,
                blockxsize=512, blockysize=512)
    cmap = {i: (*col, 255) for i, col in enumerate(C.CLASS_COLORS)} | {C.IGNORE: (0, 0, 0, 0)}
    for name, arr in (("landcover_segmentation.tif", pred),
                      ("landcover_segmentation_reliable.tif", reliable)):
        with rasterio.open(C.PRED_DIR / name, "w", **prof) as d:
            d.write(arr, 1)
            d.write_colormap(1, cmap)
            d.update_tags(classes=";".join(f"{i}={n}" for i, n in enumerate(C.CLASS_NAMES)),
                          ignore="255 = outside scene (or layover/shadow in *_reliable)")
    prof.update(nodata=0)
    with rasterio.open(C.PRED_DIR / "confidence.tif", "w", **prof) as d:
        d.write(conf, 1)

    out_res = C.RESULTS / "04_scene_prediction"
    out_res.mkdir(parents=True, exist_ok=True)
    save_class_map_png(pred, out_res / "segmentation_map_full.png",
                       title="U-Net segmentation of EOS-04 SAR, 03 Jun 2026 (all imaged pixels)")
    save_class_map_png(reliable, out_res / "segmentation_map_reliable.png",
                       title="U-Net segmentation, layover/shadow removed (black)")
    print("class share of predicted (reliable) pixels:")
    ids, n = np.unique(reliable[reliable != C.IGNORE], return_counts=True)
    for i, k in zip(ids, n):
        print(f"  {C.CLASS_NAMES[i]:15s} {100 * k / n.sum():6.2f} %")


if __name__ == "__main__":
    main()
