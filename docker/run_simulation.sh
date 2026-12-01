#!/usr/bin/env bash
set -euo pipefail
# Run N simulations inside the cellmatmod:cc3d4.6 image.
#
# Usage:
#   docker/run_simulation.sh <config.json> [num_runs] [jobs]
#
# Example (copy the config into a working directory first):
#   mkdir -p work/dextran_0
#   cp configs/published/lambda_shape_30/dextran_0/default_config.json work/dextran_0/
#   docker/run_simulation.sh work/dextran_0/default_config.json 10 2
#
# The repository is mounted at /script_cc3d in the container. No host-specific
# paths are required.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${1:?Path to a config JSON (usually a copy under work/)}"
NUM_RUNS="${2:-10}"
JOBS="${3:-2}"

if [[ "$CONFIG" != /* ]]; then
  CONFIG="$PWD/$CONFIG"
fi
# Path to the config as seen inside the container
if [[ "$CONFIG" == "$ROOT"* ]]; then
  CONFIG_IN="/script_cc3d/${CONFIG#$ROOT/}"
else
  echo "The config file must live inside the repository (or a work/ subfolder) so it can be bind-mounted." >&2
  exit 1
fi

docker run --rm \
  -v "$ROOT":/script_cc3d \
  -w /script_cc3d \
  cellmatmod:cc3d4.6 \
  conda run --no-capture-output -n cc3d_compile \
  python model/batch_run.py "$CONFIG_IN" -n "$NUM_RUNS" -j "$JOBS" --single-thread-libs
