# ISRO EOS-04 SAR land-cover understanding

Work on ISRO **EOS-04 C-band SAR** (HH + HV, MRS mode, 18 m, Level-2B) over Himachal Pradesh
and Punjab, India (scene of 03 June 2026). It contributes to the ISRO-funded project *"A Vision
Language Model for Prompt-Based Semantic Understanding of SAR Images"* (VIT Pune, 2026).

The repository has two projects that share one Python environment:

| Folder | Task | Output |
|---|---|---|
| [`Classification/`](Classification/README.md) | radiometric calibration (ISRO eqs. 1–15), RGB composites, **patch classification** with EfficientNet-B0 + SAR-feature MLP (3 classes from HH/HV-ratio rules), DEM ablation | one class per 1.2–4.6 km patch, GeoTIFF maps |
| [`Segmentation/`](Segmentation/README.md) | **pixel-level semantic segmentation**: ResNet-34 U-Net trained against independent reference labels (ESA WorldCover 2021, itself about 75 % accurate), 7 classes, spatial block split | one class per 18 m pixel, GeoTIFF map |

Segmentation reads the calibrated σ⁰ rasters and the L2B incidence-angle and layover/shadow
masks produced by the Classification pipeline (`Classification/data/...`), so Classification
step 01 must have been run first.

## Layout on this PC

```
D:\ISRO_14
├── Classification\   scripts, results, docs, archive (git) + data, papers, figures (local only)
├── Segmentation\     scripts, results (git) + data (local only)
├── sar_env\          shared Python 3.12 virtual environment (local only)
├── requirements.txt  packages for both projects
└── README.md
```

## Environment

```powershell
cd D:\ISRO_14
python -m venv sar_env
.\sar_env\Scripts\Activate.ps1
pip install -r requirements.txt   # for a GPU, install torch/torchvision first from pytorch.org (CUDA 12.1 used)
```

Tested: Windows 11, Python 3.12.1, PyTorch 2.5.1 + CUDA 12.1, NVIDIA RTX 3050 Laptop GPU (4 GB).
