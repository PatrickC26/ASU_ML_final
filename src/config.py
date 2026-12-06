"""Configuration, schema definitions, and path helpers for UCI Covertype project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "covtype.data.gz"
INFO_PATH = DATA_DIR / "covtype.info"
# COVTYPE_OUTPUT_DIR redirects results, e.g. for quick smoke runs.
OUTPUT_DIR = Path(os.environ.get("COVTYPE_OUTPUT_DIR", PROJECT_ROOT / "outputs"))
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
REPORTS_DIR = OUTPUT_DIR / "reports"

RANDOM_STATE = 42

QUANTITATIVE_COLS = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

WILDERNESS_COLS = [f"Wilderness_Area{i}" for i in range(1, 5)]
SOIL_COLS = [f"Soil_Type{i}" for i in range(1, 41)]
FEATURE_COLS = QUANTITATIVE_COLS + WILDERNESS_COLS + SOIL_COLS
TARGET_COL = "Cover_Type"
ALL_COLS = FEATURE_COLS + [TARGET_COL]

COVER_TYPE_NAMES = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

WILDERNESS_NAMES = {
    1: "Rawah",
    2: "Neota",
    3: "Comanche Peak",
    4: "Cache la Poudre",
}

# Mapping Soil_Type1..Soil_Type40 -> USFS ELU 4-digit code (from covtype.info)
SOIL_ELU_CODES = {
    1: "2702", 2: "2703", 3: "2704", 4: "2705", 5: "2706",
    6: "2717", 7: "3501", 8: "3502", 9: "4201", 10: "4703",
    11: "4704", 12: "4744", 13: "4758", 14: "5101", 15: "5151",
    16: "6101", 17: "6102", 18: "6731", 19: "7101", 20: "7102",
    21: "7103", 22: "7201", 23: "7202", 24: "7700", 25: "7701",
    26: "7702", 27: "7709", 28: "7710", 29: "7745", 30: "7746",
    31: "7755", 32: "7756", 33: "7757", 34: "7790", 35: "8703",
    36: "8707", 37: "8708", 38: "8771", 39: "8772", 40: "8776",
}

CLIMATIC_ZONE_NAMES = {
    1: "Lower montane dry",
    2: "Lower montane",
    3: "Montane dry",
    4: "Montane",
    5: "Montane dry & montane",
    6: "Montane & subalpine",
    7: "Subalpine",
    8: "Alpine",
}

GEOLOGIC_ZONE_NAMES = {
    1: "Alluvium",
    2: "Glacial",
    3: "Shale",
    4: "Sandstone",
    5: "Mixed sedimentary",
    6: "Unspecified",
    7: "Igneous & metamorphic",
    8: "Volcanic",
}


def ensure_output_dirs() -> None:
    """Create output subdirectories if they do not exist."""
    for d in (OUTPUT_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def run_output_dirs(sample: int | None) -> tuple[Path, Path]:
    """(figures, reports) for a run. Subsample runs get their own folder so they never
    overwrite the full-data results in outputs/figures and outputs/reports."""
    ensure_output_dirs()
    if not sample:
        return FIGURES_DIR, REPORTS_DIR
    base = OUTPUT_DIR / f"sample_{sample}"
    figures, reports = base / "figures", base / "reports"
    for d in (figures, reports):
        d.mkdir(parents=True, exist_ok=True)
    return figures, reports
