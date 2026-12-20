# EOS-04 SAR semantic segmentation (7 land-cover classes, 18 m pixels)

Pixel-level land-cover segmentation of the ISRO **EOS-04** C-band SAR scene of **03 June 2026**
(MRS mode, HH + HV, Level-2B, Himachal Pradesh / Punjab), with a **ResNet-34 U-Net** trained
against an **independent ground truth (ESA WorldCover 2021)** and tested on held-out regions
of the scene.

![prediction](results/04_scene_prediction/segmentation_map_reliable.png)

## What is new compared with `Classification/`

| | Classification (patch) | Segmentation (this folder) |
|---|---|---|
| Output | one label per 1.2–4.6 km patch | one label per 18 m pixel |
| Labels | HH/HV-ratio thresholds (also a model input → partly circular) | ESA WorldCover 2021, independent of the EOS-04 data |
| Classes | 3 (dense forest, mix, urban) | 7 (forest, low vegetation, cropland, built-up, bare/sparse, snow and ice, water) |
| Split | random patches | whole 18 km blocks (spatial split, no neighbour leakage) |
| Layover / shadow | ignored | ignored in loss and metrics; masked in the reliable map |

## Pipeline

All scripts are in `scripts/` and run from `D:\ISRO_14` with the shared environment:
`sar_env\Scripts\python Segmentation\scripts\<script>.py`

| Step | Script | What it does | Time (RTX 3050) |
|---|---|---|---|
| 1 | `01_make_ground_truth.py` | Reprojects WorldCover (10 m) onto the EOS-04 grid (18 m, EPSG:32643, majority resampling), groups 11 codes → 7 classes, sets layover/shadow/outside to 255 | 1 min |
| 2 | `02_build_dataset.py` | 4-channel normalised input stack (HH σ⁰ dB, HV σ⁰ dB, HH−HV dB, local incidence angle) as a float16 memory map; spatial block split | 0.5 min |
| 3 | `03_train_unet.py` | U-Net training, 40 epochs × 250 batches of 12 × 256² windows (`--smoke` for a quick check) | 27 min |
| 4 | `04_predict_scene.py --tta` | Whole-scene inference (512 px tiles, 64 px margin, flip TTA) → GeoTIFFs | 1.5 min |
| 5 | `05_evaluate.py` | Test-block metrics, confusion matrices, per-pixel baseline, example figure | 1 min |

Shared modules: `config.py` (paths, classes, colours), `model.py`, `data_utils.py`, `viz.py`.

Input data: the calibrated σ⁰ rasters from `Classification/data/01_calibration/calibrated_L2B/03JUN2026_*`
and the L2B `*_lia.tif` / `*_mask.tif` from `Classification/data/00_input/raw/`. The WorldCover
tile is downloaded once from the public ESA bucket:

```
https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N30E075_Map.tif
→ Segmentation/data/00_input/worldcover/
```

### Class design

The WorldCover codes are grouped into classes that dual-pol C-band can physically separate:

| Id | Class | WorldCover codes | Share of labelled pixels | Scattering behaviour |
|---:|---|---|---:|---|
| 0 | Forest | 10 tree cover | 53.8 % | volume scattering, high HV |
| 1 | Low vegetation | 20 shrub, 30 grass, 100 moss/lichen | 11.5 % | weaker volume scattering |
| 2 | Cropland | 40 | 27.4 % | surface + some volume, smooth fields |
| 3 | Built-up | 50 | 4.4 % | double bounce, high HH and HH/HV |
| 4 | Bare / sparse | 60 | 0.9 % | rough surface scattering, low HV |
| 5 | Snow and ice | 70 | 0.5 % | low backscatter (wet snow in June) |
| 6 | Water | 80, 90 | 1.5 % | specular, very low HH and HV |

255 = ignored: layover (ISRO mask 16), shadow (64), outside the scene (0), no σ⁰ value.
About 44 % of the raster is ignored: 24 % lies outside the imaged footprint, 17 % is layover and
3 % shadow. Layover and shadow make up about 27 % of the imaged area.

### Spatial split

The scene is cut into 1024 px (18.4 km) blocks; 87 blocks with ≥ 10 % labelled pixels are
assigned to train / val / test (60 / 13 / 14 blocks, 70 / 13.5 / 16.7 % of labelled pixels).
Out of 5000 random assignments the one with the most similar class shares across splits was
kept. Normalisation statistics come from training blocks only. Map: `results/02_dataset/split_map.png`.

### Model and training

* U-Net, ResNet-34 encoder (ImageNet weights, first convolution rebuilt for 4 channels), 24.4 M parameters.
* Loss: class-weighted cross-entropy (√(median freq / freq)) + Dice, label 255 ignored.
* Half of the training windows are centred on a randomly chosen class, so the rare classes appear often.
* AdamW, one-cycle LR (max 5e-4), mixed precision, flips + 90° rotations.
* Model selection on validation-block mean IoU (best: epoch 36, val mIoU 0.499 without TTA).

## Results (held-out test blocks, 9.7 M labelled pixels)

| Model | Split | Overall acc. | Kappa | mean IoU | mean F1 |
|---|---|---:|---:|---:|---:|
| **U-Net (this work)** | test | **0.768** | **0.613** | **0.471** | **0.616** |
| U-Net | val | 0.768 | 0.641 | 0.506 | 0.653 |
| Per-pixel gradient boosting (same 4 channels, no context) | test | 0.476 | 0.287 | 0.206 | 0.316 |

| Class (test) | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Forest | 0.825 | 0.843 | 0.834 | 0.715 |
| Low vegetation | 0.519 | 0.389 | 0.445 | 0.286 |
| Cropland | 0.781 | 0.830 | 0.805 | 0.673 |
| Built-up | 0.525 | 0.522 | 0.524 | 0.355 |
| Bare / sparse | 0.277 | 0.376 | 0.319 | 0.190 |
| Snow and ice | 0.699 | 0.519 | 0.595 | 0.424 |
| Water | 0.807 | 0.777 | 0.792 | 0.655 |

![examples](results/05_evaluation/test_examples.png)

Full numbers: `results/05_evaluation/metrics.json`, `metrics_table.md`, `confusion_test.png`.
Training curves: `results/03_training/training_curves.png`, `history.csv`.

### Reading the results

* **Spatial context matters.** Single pixels of speckled SAR are ambiguous: the per-pixel
  model reaches 0.21 mIoU, the U-Net 0.47 on the same inputs.
* **Strong classes:** forest, cropland and water (IoU 0.65–0.72). Large reservoirs (Pong, Gobind
  Sagar), the Sutlej/Beas rivers and canals, and the urban areas of the plains are mapped cleanly.
* **Weak classes:** low vegetation vs. forest and bare/sparse vs. low vegetation are confused,
  which is expected for C-band at 18 m (similar backscatter, transition zones), and the
  WorldCover labels themselves are least accurate for shrub/grass/bare classes.
* **The upper limit is the label quality.** WorldCover 2021 has ~75 % reported overall accuracy
  and is four to five years older than the SAR scene, so an OA of 0.77 against it is close to
  what the labels can confirm. Disagreements are not always model errors.

### Limitations

* One scene, one date (June: no snow-cover dynamics, monsoon not started).
* Labels are from another sensor (Sentinel-1/2) and year (2021), with ~3 WorldCover pixels per SAR pixel.
* Layover/shadow (≈ 27 % of the imaged pixels) cannot be classified from SAR;
  `landcover_segmentation.tif` fills them from context, so use `*_reliable.tif` for analysis.
* Thin features (roads, small streams, villages < 2 pixels) are smoothed out.

## Outputs (local, `Segmentation/data/`, not on git)

| Path | Content |
|---|---|
| `01_ground_truth/gt_mask.tif`, `worldcover_on_sar_grid.tif` | ground-truth class mask, raw WorldCover codes on the SAR grid |
| `02_input_stack/stack.npy`, `gt.npy`, `gt_train.npy`, `split.json` | model input, labels, split |
| `03_training/best_model.pth`, `last_model.pth` | trained weights |
| `05_scene_prediction/landcover_segmentation_reliable.tif` | **final map** (with colour table, opens directly in QGIS) |
| `05_scene_prediction/landcover_segmentation.tif`, `confidence.tif` | map incl. layover/shadow, max softmax × 100 |

## Next steps (grant roadmap)

1. Add more EOS-04 scenes (other dates/regions from Bhoonidhi) to test generalisation across scenes.
2. Try terrain-flattened γ⁰ and DEM slope/aspect as extra channels to recover low vegetation in the hills.
3. Generate a text caption per tile from the predicted class shares + SAR statistics → SAR–text pairs for the vision-language model.
4. Text-prompted segmentation ("show water bodies") with CLIP text embeddings on top of this U-Net.
