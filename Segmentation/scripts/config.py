"""Shared paths and constants for the EOS-04 SAR semantic-segmentation pipeline.

Every script in Segmentation/scripts imports this module, so the folder layout and the
class definitions live in one place. Inputs are read from the Classification project
(calibrated sigma0, the raw L2B LIA and layover/shadow mask); everything this pipeline
writes goes to Segmentation/data (large, local only) and Segmentation/results (small,
committed to git).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # D:\ISRO_14
SEG = ROOT / "Segmentation"
CLS = ROOT / "Classification"

SCENE = "03JUN2026"
RAW_DIR = next((CLS / "data" / "00_input" / "raw").glob(f"E04_SAR_MRS_{SCENE}_*"))
CAL_DIR = CLS / "data" / "01_calibration" / "calibrated_L2B"

SAR_FILES = {
    "HH_sigma0_dB": CAL_DIR / f"{SCENE}_HH" / "HH_sigma0_unnormalized_dB.tif",
    "HV_sigma0_dB": CAL_DIR / f"{SCENE}_HV" / "HV_sigma0_unnormalized_dB.tif",
    "LIA_deg": next(RAW_DIR.glob("*_lia.tif")),
}
ISRO_MASK = next(RAW_DIR.glob("*_mask.tif"))   # 128 valid, 16 layover, 64 shadow, 0 outside

WORLDCOVER_TIF = SEG / "data" / "00_input" / "worldcover" / "ESA_WorldCover_10m_2021_v200_N30E075_Map.tif"

DATA = SEG / "data"
GT_DIR = DATA / "01_ground_truth"
STACK_DIR = DATA / "02_input_stack"
MODEL_DIR = DATA / "03_training"
EVAL_DIR = DATA / "04_evaluation"
PRED_DIR = DATA / "05_scene_prediction"
RESULTS = SEG / "results"

IGNORE = 255

# --- segmentation classes ------------------------------------------------------------
# ESA WorldCover 2021 codes -> project classes. The grouping follows what C-band HH/HV
# backscatter at 18 m can physically separate (see README "Class design"):
#   forest canopy (volume scattering, high HV), low vegetation and fields (weaker HV),
#   built-up (double bounce, high HH and HH/HV), bare rock and sparse vegetation,
#   snow/ice and water (low backscatter, specular or absorbing surfaces).
CLASSES = [
    # id, name,              WorldCover codes,             RGB for maps
    (0, "Forest",            [10],                         (34, 139, 34)),
    (1, "Low vegetation",    [20, 30, 100],                (189, 222, 102)),
    (2, "Cropland",          [40],                         (240, 150, 255)),
    (3, "Built-up",          [50],                         (220, 20, 20)),
    (4, "Bare / sparse",     [60],                         (180, 160, 120)),
    (5, "Snow and ice",      [70],                         (120, 220, 255)),
    (6, "Water",             [80, 90, 95],                 (0, 70, 200)),
]
CLASS_NAMES = [c[1] for c in CLASSES]
CLASS_COLORS = [c[3] for c in CLASSES]
NUM_CLASSES = len(CLASSES)
WORLDCOVER_TO_CLASS = {code: cid for cid, _, codes, _ in CLASSES for code in codes}

INPUT_CHANNELS = ["HH_sigma0_dB", "HV_sigma0_dB", "HH_minus_HV_dB", "LIA_deg"]

# spatial split: the scene is cut into square blocks; every block goes wholly to
# train, val or test, so neighbouring pixels never leak across the split
BLOCK = 1024          # px, 18.4 km
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
