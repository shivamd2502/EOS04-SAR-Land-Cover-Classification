# ============================================================================
# PROJECT CONTEXT (EOS-04 SAR semantic segmentation)
# Step 1 of 5: pixel-level ground truth (Segmentation/scripts/01_make_ground_truth.py)
#
# WHY THIS STEP
#   The classification work labelled patches with HH/HV-ratio thresholds. The ratio
#   is also a model input, so any accuracy measured against those labels is partly
#   circular. Here every 18 m SAR pixel gets its label from an independent source,
#   ESA WorldCover 2021 (10 m, Sentinel-1 + Sentinel-2, ~75 % global accuracy):
#     1. reproject WorldCover onto the exact EOS-04 grid (EPSG:32643, 18 m) with
#        majority (mode) resampling;
#     2. group the 11 WorldCover codes into 7 classes that C-band HH/HV can separate
#        (config.CLASSES);
#     3. set to 255 (ignored) every pixel the ISRO mask marks as layover, shadow or
#        outside the scene, and every pixel without SAR data.
#
# OUTPUT
#   Segmentation/data/01_ground_truth/worldcover_on_sar_grid.tif  raw WorldCover codes
#   Segmentation/data/01_ground_truth/gt_mask.tif                 class ids 0-6, 255 ignore
#   Segmentation/results/01_ground_truth/  class statistics + preview map
#
# RUN (from D:\ISRO_14):  sar_env\Scripts\python Segmentation\scripts\01_make_ground_truth.py
# ============================================================================
import json

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling

import config as C
from viz import save_class_map_png

WC_CODE_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
                 50: "Built-up", 60: "Bare / sparse vegetation", 70: "Snow and ice",
                 80: "Permanent water", 90: "Herbaceous wetland", 95: "Mangroves",
                 100: "Moss and lichen"}


def main():
    C.GT_DIR.mkdir(parents=True, exist_ok=True)
    out_res = C.RESULTS / "01_ground_truth"
    out_res.mkdir(parents=True, exist_ok=True)

    with rasterio.open(C.ISRO_MASK) as m:
        profile = m.profile
        isro = m.read(1)
        dst_shape, dst_transform, dst_crs = (m.height, m.width), m.transform, m.crs

    # 1. WorldCover -> SAR grid (majority of the ~3x3 WorldCover pixels per SAR pixel)
    wc = np.zeros(dst_shape, dtype=np.uint8)
    with rasterio.open(C.WORLDCOVER_TIF) as src:
        reproject(rasterio.band(src, 1), wc, dst_transform=dst_transform, dst_crs=dst_crs,
                  resampling=Resampling.mode, dst_nodata=0, num_threads=4,
                  warp_mem_limit=512)
    prof8 = profile.copy()
    prof8.update(dtype="uint8", count=1, nodata=0, compress="deflate", tiled=True,
                 blockxsize=512, blockysize=512)
    with rasterio.open(C.GT_DIR / "worldcover_on_sar_grid.tif", "w", **prof8) as d:
        d.write(wc, 1)

    # 2. pixels usable for training: ISRO "valid" (128) and finite SAR in both bands
    valid = isro == 128
    for key in ("HH_sigma0_dB", "HV_sigma0_dB"):
        with rasterio.open(C.SAR_FILES[key]) as s:
            valid &= np.isfinite(s.read(1))
    del isro

    # raw WorldCover statistics over valid SAR pixels (before grouping)
    codes, counts = np.unique(wc[valid], return_counts=True)
    raw_stats = {int(c): {"name": WC_CODE_NAMES.get(int(c), "no data"), "pixels": int(n),
                          "percent": round(100 * n / counts.sum(), 3)}
                 for c, n in zip(codes, counts)}

    # 3. group codes -> classes, everything else ignored
    lut = np.full(256, C.IGNORE, dtype=np.uint8)
    for code, cid in C.WORLDCOVER_TO_CLASS.items():
        lut[code] = cid
    gt = lut[wc]
    gt[~valid] = C.IGNORE
    del wc

    prof_gt = prof8.copy()
    prof_gt.update(nodata=C.IGNORE)
    with rasterio.open(C.GT_DIR / "gt_mask.tif", "w", **prof_gt) as d:
        d.write(gt, 1)
        d.write_colormap(1, {i: (*col, 255) for i, col in enumerate(C.CLASS_COLORS)}
                         | {C.IGNORE: (0, 0, 0, 0)})

    ids, n = np.unique(gt, return_counts=True)
    labelled = int(n[ids != C.IGNORE].sum())
    class_stats = {C.CLASS_NAMES[i]: {"id": int(i), "pixels": int(k),
                                      "percent_of_labelled": round(100 * k / labelled, 3),
                                      "area_km2": round(k * 18 * 18 / 1e6, 1)}
                   for i, k in zip(ids, n) if i != C.IGNORE}
    summary = {"scene": C.SCENE, "grid": f"{dst_shape[1]} x {dst_shape[0]} px, 18 m, {dst_crs}",
               "total_pixels": int(gt.size), "labelled_pixels": labelled,
               "ignored_pixels": int(gt.size - labelled),
               "worldcover_codes_on_valid_pixels": raw_stats, "classes": class_stats}
    (out_res / "class_statistics.json").write_text(json.dumps(summary, indent=2))

    save_class_map_png(gt, out_res / "ground_truth_map.png",
                       title="Ground truth: ESA WorldCover 2021 on the EOS-04 grid "
                             "(black = layover / shadow / outside, ignored)")
    print(json.dumps(summary["classes"], indent=2))
    print("labelled", labelled, "of", gt.size)


if __name__ == "__main__":
    main()
