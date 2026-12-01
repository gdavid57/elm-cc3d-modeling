#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Generate supplementary panels S2C, S3C and S4C for the CellMatMod publication.

Each panel shows every segmented group at the final time-point (t11) for a given
dextran condition, rendered as a 3D isosurface with PyVista (same style as the
experimental snapshot in Figure 3A).  The mosaic layout is adapted automatically
to the total number of groups so the aspect ratio stays roughly square.

Outputs are written to figures/microscopy/:
    FigureS2C.(png|pdf)  — all groups, dextran 0
    FigureS3C.(png|pdf)  — all groups, dextran 1
    FigureS4C.(png|pdf)  — all groups, dextran 2
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    import pyvista as pv  # type: ignore
    pv.OFF_SCREEN = True
except Exception:
    pv = None

try:
    import tifffile  # type: ignore
except Exception:
    tifffile = None


ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "raw" / "microscopy" / "images"
OUT_DIR = ROOT / "figures" / "output" / "microscopy"
FIGSHARE_HINT = (
    "Unpack the FigShare confocal stacks into data/raw/microscopy/images/ "
    "(DOI to come). See data/raw/README.md."
)

# View parameters matching Figure 3A experimental panels.
DEFAULT_VIEW: dict = {"camera_position": "yz", "zoom": 1.4}

# Thumbnail resolution used both for the PyVista window and the mosaic DPI.
_THUMB_PX = 400
_DPI = 150


def _extract_instance_mask(path: Path, label: int, margin: int = 4) -> np.ndarray | None:
    """Return a tight 3-D boolean crop of *label* in the segmentation *path*."""
    if tifffile is None or not path.exists():
        return None
    labels = np.squeeze(np.asarray(tifffile.imread(str(path))))
    if labels.ndim != 3:
        return None
    mask = labels == label
    if not np.any(mask):
        return None
    coords = np.argwhere(mask)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    z0 = max(0, z0 - margin)
    y0 = max(0, y0 - margin)
    x0 = max(0, x0 - margin)
    z1 = min(mask.shape[0], z1 + margin)
    y1 = min(mask.shape[1], y1 + margin)
    x1 = min(mask.shape[2], x1 + margin)
    return mask[z0:z1, y0:y1, x0:x1].astype(np.uint8)


def _render_instance_3d(mask: np.ndarray, view: dict) -> np.ndarray | None:
    """Render *mask* with PyVista and return an RGBA screenshot array."""
    if pv is None or mask is None:
        return None
    if mask.ndim != 3 or mask.sum() == 0:
        return None

    plotter = pv.Plotter(off_screen=True, window_size=(_THUMB_PX, _THUMB_PX))
    plotter.set_background("white")
    try:
        mesh = pv.wrap(mask).contour([0.5])
    except Exception:
        plotter.close()
        return None
    if mesh.n_points == 0:
        plotter.close()
        return None

    plotter.add_mesh(mesh, color="#3f7fba", smooth_shading=True, opacity=0.95, specular=0.35)
    plotter.camera_position = view.get("camera_position", "iso")
    try:
        if view.get("azimuth") is not None:
            plotter.camera.Azimuth(float(view["azimuth"]))
        if view.get("elevation") is not None:
            plotter.camera.Elevation(float(view["elevation"]))
        if view.get("roll") is not None:
            plotter.camera.Roll(float(view["roll"]))
        plotter.camera.Zoom(float(view.get("zoom", 1.2)))
    except Exception:
        pass

    img = plotter.screenshot(None, return_img=True)
    plotter.close()
    return img


def _collect_groups(dex_key: str, time_index: int = 11) -> list[tuple[str, int, Path]]:
    """Collect all (sample_name, label_id, tiff_path) entries for *dex_key* at *time_index*."""
    if tifffile is None:
        return []
    dex_dir = IMG_DIR / dex_key
    groups: list[tuple[str, int, Path]] = []
    if not dex_dir.is_dir():
        return groups

    for sample_dir in sorted(dex_dir.iterdir()):
        if not sample_dir.is_dir():
            continue
        name = sample_dir.name
        t = f"t{time_index:02d}"
        preferred = sample_dir / f"{name}_{t}_group_instance_segmentation.tiff"
        fallback  = sample_dir / f"{name}_{t}_group_instances.tiff"
        path = preferred if preferred.exists() else (fallback if fallback.exists() else None)
        if path is None:
            continue

        labels = np.squeeze(np.asarray(tifffile.imread(str(path))))
        ids = np.unique(labels)
        ids = ids[ids > 0]
        for lid in ids.tolist():
            groups.append((name, int(lid), path))

    return groups


def build_mosaic_for_dextran(
    dex_key: str,
    fig_name: str,
    view: dict | None = None,
    time_index: int = 11,
    min_voxels: int = 50,
) -> None:
    """Render every group in *dex_key* and write the mosaic to OUT_DIR."""
    if tifffile is None:
        print(f"  [skip] tifffile not available — cannot build {fig_name}")
        return
    if pv is None:
        print(f"  [skip] pyvista not available — cannot build {fig_name}")
        return

    _view = view if view is not None else DEFAULT_VIEW

    print(f"  Collecting groups for {dex_key}...")
    entries = _collect_groups(dex_key, time_index)
    print(f"  Found {len(entries)} group labels across all samples")

    # Render each group
    rendered: list[tuple[str, int, np.ndarray]] = []
    for sample_name, lid, path in entries:
        mask = _extract_instance_mask(path, lid)
        if mask is None or int(mask.sum()) < min_voxels:
            continue
        img = _render_instance_3d(mask, _view)
        if img is not None:
            rendered.append((sample_name, lid, img))
        else:
            print(f"    Warning: could not render {sample_name} group {lid}")

    n = len(rendered)
    if n == 0:
        print(f"  No renderable groups found for {dex_key}, skipping {fig_name}")
        return

    # Mosaic geometry: roughly square
    n_cols = math.ceil(math.sqrt(n))
    n_rows = math.ceil(n / n_cols)
    inch = _THUMB_PX / _DPI

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * inch, n_rows * inch),
        squeeze=False,
    )

    for idx, (sample_name, lid, img) in enumerate(rendered):
        r, c = divmod(idx, n_cols)
        ax = axes[r, c]
        ax.imshow(img)
        ax.set_title(f"{sample_name} #{lid}", fontsize=5, pad=1)
        ax.axis("off")

    # Hide unused cells
    for idx in range(n, n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        axes[r, c].set_visible(False)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01,
                        hspace=0.10, wspace=0.04)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"Figure{fig_name}"
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {stem}: {n} groups in a {n_rows}×{n_cols} mosaic → {OUT_DIR}")


def build_microscopy_sm_figures(time_index: int = 11, view: dict | None = None) -> None:
    """Entry point: build FigureS2C, S3C and S4C."""
    if not IMG_DIR.exists():
        raise FileNotFoundError(
            "Cannot build Figures S2C, S3C and S4C because raw microscopy images "
            f"are missing:\n  - {IMG_DIR}\n\n{FIGSHARE_HINT}"
        )
    configs = [
        ("dextran_0", "S2C"),
        ("dextran_1", "S3C"),
        ("dextran_2", "S4C"),
    ]
    for dex_key, fig_name in configs:
        print(f"\nBuilding Figure{fig_name} ({dex_key})...")
        build_mosaic_for_dextran(dex_key, fig_name, view=view, time_index=time_index)


if __name__ == "__main__":
    build_microscopy_sm_figures()
