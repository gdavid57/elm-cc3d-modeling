# SPDX-License-Identifier: GPL-3.0-or-later
"""Standard locations inside this repository."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

DATA_DERIVED = REPO_ROOT / "data" / "derived"
DATA_RAW = REPO_ROOT / "data" / "raw"

MICROSCOPY_METRICS = DATA_DERIVED / "microscopy"
RHEOLOGY_FITS = DATA_DERIVED / "rheology"
PUBLISHED_SIM_RESULTS = DATA_DERIVED / "simulations"

# Expected after unpacking the FigShare archive (not tracked in git):
#   data/raw/microscopy/images/{dextran_0,dextran_1,dextran_2}/
#   data/raw/rheology/{dextran_0,dextran_1,dextran_2}/
# Official simulation snapshots can be unpacked into
#   data/derived/simulations/dextran_{0,1,2}/run_*/
# alongside the aggregated CSV files already in the repository.
MICROSCOPY_IMAGES = DATA_RAW / "microscopy" / "images"
RHEOLOGY_RAW = DATA_RAW / "rheology"

FIGURE_OUTPUT = REPO_ROOT / "figures" / "output"
CONFIGS_PUBLISHED = REPO_ROOT / "configs" / "published" / "lambda_shape_30"
