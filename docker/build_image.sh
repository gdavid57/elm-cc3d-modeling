#!/usr/bin/env bash
set -euo pipefail
# Build the CompuCell3D 4.6 image with the custom BacteriaShapeBis and ZenerMedium plugins.
# Run from anywhere; the build context is this docker/ directory.
ROOT="$(cd "$(dirname "$0")" && pwd)"
docker build -t cellmatmod:cc3d4.6 "$ROOT"
