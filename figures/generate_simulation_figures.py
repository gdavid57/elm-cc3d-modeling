#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Generate Figures 7 and 8 for the CellMatMod publication.

Outputs in figures/output/simulations/:
  - Figure7.(png|pdf)  -- experimental vs simulated 3D colonies
  - Figure8.(png|pdf)  -- solidity and voxel-voxel distance distributions

Figure 8 uses only the derived CSVs already in the repository.
Figure 7 also needs raw microscopy images and official simulation
snapshots (FigShare; see data/raw/README.md).
"""

from __future__ import annotations

import argparse
import sys
import json
import re
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
SIM_DATA_DIRS = {
    0: ROOT / "data" / "derived" / "simulations" / "dextran_0",
    1: ROOT / "data" / "derived" / "simulations" / "dextran_1",
    2: ROOT / "data" / "derived" / "simulations" / "dextran_2",
}
EXP_DATA_DIR = ROOT / "data" / "derived" / "microscopy"
EXP_IMAGE_DIR = ROOT / "data" / "raw" / "microscopy" / "images"
CONFIGS_PUBLISHED = ROOT / "configs" / "published" / "lambda_shape_30"
OUT_DIR = ROOT / "figures" / "output" / "simulations"
FIGSHARE_HINT = (
    "Unpack the FigShare archive (DOI to come) as described in data/raw/README.md, "
    "or symlink the corresponding folders from a local copy of the data."
)


def _dex_index(dex) -> int:
    if isinstance(dex, str):
        return int(str(dex).replace("dextran_", ""))
    return int(dex)


def _sim_dir(dex) -> Path:
    """Return the simulation directory for a dextran condition (0, 1, 2 or 'dextran_N')."""
    return SIM_DATA_DIRS[_dex_index(dex)]


def _sim_config_path(dex) -> Path:
    """Published config for voxel-size conversion (not the run output folder)."""
    published = CONFIGS_PUBLISHED / f"dextran_{_dex_index(dex)}" / "default_config.json"
    if published.exists():
        return published
    return _sim_dir(dex) / "default_config.json"


def _missing_data_error(figure: str, missing: list[Path]) -> None:
    listing = "\n".join(f"  - {p}" for p in missing)
    raise FileNotFoundError(
        f"Cannot build {figure} because required data are missing:\n"
        f"{listing}\n\n{FIGSHARE_HINT}"
    )
DEXTRAN_LEVELS = [0, 1, 2]
_VIRIDIS = plt.get_cmap("viridis")
DEXTRAN_COLORS = {
    0: _VIRIDIS(0.15),
    1: _VIRIDIS(0.5),
    2: _VIRIDIS(0.85),
}

# User-editable dictionary for panel A.
# - exp: choose sample/time and view angle for experimental instance segmentation
# - sim: choose run/snapshot and view angle for simulation snapshot
FIGURE3_IMAGE_SELECTION = {
    "dextran_0": {
        "label": "0 wt% dextran",
        "exp": {
            "sample": "sample_2",
            "time_index": 11,
            "instance_label": 8,
            # Optional override. If None, path is auto-built from sample/time.
            "instance_file": None,
            # camera_position: PyVista preset ("xy" = top-down along Z, "iso", etc.)
            # azimuth/elevation/roll/zoom applied on top of the preset.
            "view": {"camera_position": "yz", "zoom": 1.4},
        },
        "sim": {
            # tau_M re-run (Dec 2026): run 0, combined silhouette/solidity rank
            # 1/10 against exp sample_2 g8 (IoU 0.84).
            "run": 0,
            "snapshot_mcs": 21600,
            # Optional override. If None, path is auto-built from run/mcs.
            "snapshot_file": None,
            "view": {"azimuth": 60, "elevation": -40, "roll": 0, "flip_vertical": False},
        },
    },
    "dextran_1": {
        "label": "1 wt% dextran",
        "exp": {
            "sample": "sample_3",
            "time_index": 11,
            "instance_label": 5,
            "instance_file": None,
            "view": {"camera_position": "yz", "zoom": 1.4},
        },
        "sim": {
            # tau_M re-run (Dec 2026): run 0, combined rank 1/10 against exp
            # sample_3 g5 (IoU 0.79).
            "run": 0,
            "snapshot_mcs": 21600,
            "snapshot_file": None,
            "view": {"azimuth": 0, "elevation": -40, "roll": 180, "flip_vertical": True},
        },
    },
    "dextran_2": {
        "label": "2 wt% dextran",
        "exp": {
            "sample": "sample_7",
            "time_index": 11,
            "instance_label": 2,
            "instance_file": None,
            "view": {"camera_position": "yz", "zoom": 1.4},
        },
        "sim": {
            # tau_M re-run (Dec 2026): run 4, chosen visually against exp
            # sample_7 g2 (open C/ring cluster); shown left-right mirrored.
            "run": 4,
            "snapshot_mcs": 21600,
            "snapshot_file": None,
            "view": {"azimuth": 240, "elevation": 20, "roll": 0, "flip_vertical": False, "flip_horizontal": True},
        },
    },
}


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (7.0, 5.2),
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.dpi": 400,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")


def _resolve_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


def _load_mip_image(path: Path, is_sim: bool) -> np.ndarray:
    if tifffile is not None:
        arr = tifffile.imread(path)
    else:
        # Fallback for environments without tifffile.
        arr = mpimg.imread(path)
    if arr.ndim == 3:
        # stack z,y,x -> MIP y,x
        mip = np.max(arr, axis=0)
    elif arr.ndim == 2:
        mip = arr
    else:
        mip = np.squeeze(arr)
        if mip.ndim > 2:
            mip = np.max(mip, axis=0)
    mip = np.asarray(mip)
    if is_sim:
        # simulation snapshots are typically label maps
        return mip.astype(float)
    return mip.astype(float)


def _experimental_instance_path(dex_key: str, item: dict) -> Path | None:
    exp_cfg = item.get("exp", {})
    override = _resolve_path(exp_cfg.get("instance_file"))
    if override is not None:
        return override

    sample = exp_cfg.get("sample")
    t_idx = int(exp_cfg.get("time_index", 11))
    if not sample:
        return None
    base = EXP_IMAGE_DIR / dex_key / sample
    # Preferred filename requested by user, with fallback to existing naming.
    preferred = base / f"{sample}_t{t_idx:02d}_group_instance_segmentation.tiff"
    fallback = base / f"{sample}_t{t_idx:02d}_group_instances.tiff"
    return preferred if preferred.exists() else fallback


def _simulation_snapshot_path(dex_key: str, item: dict) -> Path | None:
    sim_cfg = item.get("sim", {})
    override = _resolve_path(sim_cfg.get("snapshot_file"))
    if override is not None:
        return override

    run = int(sim_cfg.get("run", 0))
    mcs = int(sim_cfg.get("snapshot_mcs", 21600))
    snapshots_dir = _sim_dir(dex_key) / f"run_{run}" / "snapshots"
    target = snapshots_dir / f"snapshot_{mcs:07d}.tiff"
    if target.exists():
        return target
    # Robust fallback: pick nearest available snapshot in the run.
    candidates = sorted(snapshots_dir.glob("snapshot_*.tiff"))
    if not candidates:
        return target
    def _extract_mcs(p: Path) -> int:
        m = re.search(r"snapshot_(\d+)\.tiff$", p.name)
        return int(m.group(1)) if m else -1
    return min(candidates, key=lambda p: abs(_extract_mcs(p) - mcs))



# Physical scales used for Figure 7 scale bars.
# Experiment: analysis scripts (calculate_cell_metrics.RESOLUTIONS, compute_shape_metrics)
# use Z = 0.33 µm/voxel and X/Y = 0.11 µm/voxel. TIFF tags are not usable (1,1 / NONE).
# pv.wrap(mask) maps array axes (Z, Y, X) onto VTK (x, y, z), so wrap spacing is (Z, Y, X).
# Simulation: 1 CC3D voxel = ℓ0 = (v_E.coli_REAL / V_spherocylinder)^(1/3) with
# v_E.coli_REAL = 1 µm³ (see paper and compute_shape_metrics.sim_voxel_size_um).
RENDER_WINDOW = (900, 700)
EXP_VOXEL_Z_UM = 0.33
EXP_VOXEL_XY_UM = 0.11
EXP_WRAP_SPACING_UM = (EXP_VOXEL_Z_UM, EXP_VOXEL_XY_UM, EXP_VOXEL_XY_UM)
# Margin applied to the half-height needed to fit both objects in a column.
_PARALLEL_SCALE_MARGIN = 1.14


def _spherocylinder_volume(major: float, minor: float) -> float:
    return 0.25 * np.pi * minor**2 * (major - minor) + np.pi * minor**3 / 6.0


def _sim_voxel_um(dextran_key: str) -> float:
    """Return ℓ0 in µm/voxel for a dextran condition, from that run family's config."""
    cfg_path = _sim_config_path(dextran_key)
    with cfg_path.open() as fh:
        cfg = json.load(fh)
    gsp = cfg.get("growth_steppable_params", {})
    major = float(gsp.get("initial_major_length", 15.0))
    minor = float(gsp.get("minor_length", 10.0))
    return float((1.0 / _spherocylinder_volume(major, minor)) ** (1.0 / 3.0))


def _apply_view_angles(plotter, view: dict, *, preset_default: str = "iso") -> None:
    """Set camera preset and incremental angles. Does not call Zoom."""
    plotter.enable_parallel_projection()
    preset = view.get("camera_position", preset_default)
    plotter.camera_position = preset
    if view.get("azimuth") is not None:
        plotter.camera.Azimuth(float(view["azimuth"]))
    if view.get("elevation") is not None:
        plotter.camera.Elevation(float(view["elevation"]))
    if view.get("roll") is not None:
        plotter.camera.Roll(float(view["roll"]))


def _center_camera_on_bounds(plotter) -> None:
    b = plotter.bounds
    center = np.array(
        [(b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0, (b[4] + b[5]) / 2.0],
        dtype=float,
    )
    cam = plotter.camera
    offset = np.asarray(cam.position, dtype=float) - np.asarray(cam.focal_point, dtype=float)
    if np.linalg.norm(offset) < 1e-9:
        offset = np.array([0.0, 0.0, 1.0], dtype=float)
    cam.focal_point = center.tolist()
    cam.position = (center + offset).tolist()


def _camera_basis(plotter):
    cam = plotter.camera
    fp = np.asarray(cam.focal_point, dtype=float)
    pos = np.asarray(cam.position, dtype=float)
    look = fp - pos
    n = np.linalg.norm(look)
    if n < 1e-12:
        look = np.array([0.0, 0.0, -1.0], dtype=float)
    else:
        look = look / n
    up = np.asarray(cam.up, dtype=float)
    up = up - np.dot(up, look) * look
    un = np.linalg.norm(up)
    if un < 1e-12:
        up = np.array([0.0, 1.0, 0.0], dtype=float)
        up = up - np.dot(up, look) * look
        un = np.linalg.norm(up)
    up = up / un
    right = np.cross(look, up)
    rn = np.linalg.norm(right)
    right = right / rn
    up = np.cross(right, look)
    return fp, right, up


def _actor_points(plotter) -> np.ndarray | None:
    """Collect world-coordinate points from all mesh actors (fallback: AABB corners)."""
    pts: list[np.ndarray] = []
    actors = getattr(plotter, "actors", {}) or {}
    for actor in actors.values():
        dataset = None
        mapper = getattr(actor, "mapper", None)
        if mapper is not None:
            dataset = getattr(mapper, "dataset", None)
        if dataset is None and hasattr(actor, "GetMapper"):
            mapper = actor.GetMapper()
            if mapper is not None:
                dataset = mapper.GetInput() if hasattr(mapper, "GetInput") else None
        if dataset is None:
            continue
        arr = np.asarray(dataset.points) if hasattr(dataset, "points") else None
        if arr is None or arr.size == 0:
            continue
        pts.append(np.asarray(arr, dtype=float))
    if pts:
        return np.vstack(pts)
    b = plotter.bounds
    return np.array(
        [
            [x, y, z]
            for x in (b[0], b[1])
            for y in (b[2], b[3])
            for z in (b[4], b[5])
        ],
        dtype=float,
    )


def _needed_parallel_scale(plotter, window_size=RENDER_WINDOW, margin: float = _PARALLEL_SCALE_MARGIN) -> float:
    """Half-height of the view (µm) required to fit the projected mesh, plus margin."""
    _center_camera_on_bounds(plotter)
    fp, right, up = _camera_basis(plotter)
    points = _actor_points(plotter)
    rel = points - fp
    half_w = float(np.max(np.abs(rel @ right)))
    half_h = float(np.max(np.abs(rel @ up)))
    W, H = window_size
    return float(max(half_h, half_w * (H / float(W))) * margin)


def _set_clipping(plotter) -> None:
    b = plotter.bounds
    diag = float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]]))
    pos = np.asarray(plotter.camera.position, dtype=float)
    fp = np.asarray(plotter.camera.focal_point, dtype=float)
    dist = float(np.linalg.norm(pos - fp))
    near = max(dist - 2.0 * diag - 1.0, 0.01)
    far = dist + 2.0 * diag + 1.0
    plotter.camera.clipping_range = (near, far)


def _finalize_parallel_camera(plotter, view: dict, parallel_scale: float, *, preset_default: str = "iso") -> None:
    _apply_view_angles(plotter, view, preset_default=preset_default)
    _center_camera_on_bounds(plotter)
    plotter.camera.parallel_scale = float(parallel_scale)
    _set_clipping(plotter)
    plotter.render()


def _screenshot_plotter(plotter, view: dict):
    img = plotter.screenshot(None, return_img=True)
    plotter.close()
    if img is None:
        return None
    img = np.ascontiguousarray(np.asarray(img).copy())
    if view.get("flip_vertical"):
        # Strict top-bottom image flip. This is a mirror (changes chirality);
        # a camera roll of 180° would also swap left and right.
        img = np.ascontiguousarray(img[::-1].copy())
    if view.get("flip_horizontal"):
        # Strict left-right image flip of the rendered 3D panel only (mirror);
        # scale bars and labels are drawn afterwards by matplotlib, so they are unaffected.
        img = np.ascontiguousarray(img[:, ::-1].copy())
    return img


def _nice_scalebar_um(fov_width_um: float) -> float:
    """Pick a round bar length of 5, 10 or 20 µm, suited to the field of view."""
    if fov_width_um < 15.0:
        return 5.0
    if fov_width_um < 35.0:
        return 10.0
    return 20.0


def _draw_shared_scalebar(fig, ax_top, ax_bot, length_um: float, um_per_pixel: float) -> None:
    """Draw one horizontal scale bar in the gap between the experimental and simulation axes."""
    if not ax_top.images or not ax_bot.images:
        return
    im = ax_top.images[0]
    bbox = im.get_window_extent()
    bbox_bot = ax_bot.images[0].get_window_extent()
    ncols = int(im.get_array().shape[1])
    length_px = float(length_um) / float(um_per_pixel)
    bar_disp = length_px * (bbox.width / float(ncols))
    cx = 0.5 * (bbox.x0 + bbox.x1)
    # Mid-gap between the two rendered images (display coordinates).
    y_gap_disp = 0.5 * (bbox.y0 + bbox_bot.y1)
    inv = fig.transFigure.inverted()
    x0, y0 = inv.transform((cx - 0.5 * bar_disp, y_gap_disp))
    x1, _ = inv.transform((cx + 0.5 * bar_disp, y_gap_disp))
    tick = 0.005
    fig.add_artist(
        plt.Line2D(
            [x0, x1], [y0, y0],
            transform=fig.transFigure,
            color="black",
            linewidth=1.7,
            solid_capstyle="butt",
            clip_on=False,
            zorder=10,
        )
    )
    fig.add_artist(
        plt.Line2D(
            [x0, x0], [y0 - 0.35 * tick, y0 + 0.35 * tick],
            transform=fig.transFigure,
            color="black",
            linewidth=1.3,
            solid_capstyle="butt",
            clip_on=False,
            zorder=10,
        )
    )
    fig.add_artist(
        plt.Line2D(
            [x1, x1], [y0 - 0.35 * tick, y0 + 0.35 * tick],
            transform=fig.transFigure,
            color="black",
            linewidth=1.3,
            solid_capstyle="butt",
            clip_on=False,
            zorder=10,
        )
    )
    label = f"{int(length_um)} µm" if float(length_um).is_integer() else f"{length_um:g} µm"
    fig.text(
        0.5 * (x0 + x1),
        y0 - 0.003,
        label,
        ha="center",
        va="top",
        fontsize=8,
        color="black",
        transform=fig.transFigure,
        zorder=10,
        clip_on=False,
    )


def _cell_surface_mesh(labels: np.ndarray, cell_id: int, voxel_um: float = 1.0):
    if pv is None:
        return None
    try:
        from skimage import measure
    except Exception:
        return None
    try:
        from scipy.ndimage import gaussian_filter
    except Exception:
        gaussian_filter = None

    mask = (labels == cell_id).astype(np.float32)
    if not np.any(mask):
        return None

    mask = np.pad(mask, 1, mode="constant")
    if gaussian_filter is not None:
        mask = gaussian_filter(mask, sigma=0.75)

    try:
        verts, faces, _, _ = measure.marching_cubes(mask, level=0.5)
    except ValueError:
        return None

    points = np.column_stack((
        verts[:, 2] - 1.0,
        verts[:, 1] - 1.0,
        verts[:, 0] - 1.0,
    )) * float(voxel_um)
    pv_faces = np.column_stack((
        np.full(len(faces), 3, dtype=np.int64),
        faces.astype(np.int64),
    )).ravel()

    mesh = pv.PolyData(points, pv_faces)
    try:
        mesh = mesh.smooth_taubin(n_iter=60, pass_band=0.08)
        mesh = mesh.compute_normals(
            point_normals=True,
            cell_normals=False,
            auto_orient_normals=True,
            consistent_normals=True,
            splitting=False,
        )
    except Exception:
        pass
    return mesh


def _build_sim_plotter(path: Path, view: dict, colormap: str = "tab20", max_instances: int = 500, voxel_um: float = 1.0):
    if pv is None or tifffile is None or not path.exists():
        return None
    labels = tifffile.imread(path)
    labels = np.asarray(labels)
    if labels.ndim != 3:
        labels = np.squeeze(labels)
        if labels.ndim != 3:
            return None
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if ids.size == 0:
        return None
    ids = ids[:max_instances]

    plotter = pv.Plotter(off_screen=True, window_size=RENDER_WINDOW)
    plotter.set_background("white")
    try:
        plotter.disable_depth_peeling()
    except Exception:
        try:
            plotter.renderer.SetUseDepthPeeling(0)
        except Exception:
            pass
    cmap = plt.get_cmap(colormap)
    n_rendered = 0
    for i, cid in enumerate(ids):
        mesh = _cell_surface_mesh(labels, int(cid), voxel_um=voxel_um)
        if mesh is None or mesh.n_cells == 0:
            continue
        color = cmap(i % cmap.N)[:3]
        plotter.add_mesh(
            mesh,
            color=color,
            smooth_shading=True,
            show_edges=False,
            ambient=0.25,
            diffuse=0.80,
            opacity=1.0,
            specular=0.40,
            specular_power=25,
        )
        n_rendered += 1
    if n_rendered == 0:
        plotter.close()
        return None
    return plotter


def _measure_sim_parallel_scale(path: Path, view: dict, voxel_um: float, colormap: str = "tab20") -> float | None:
    plotter = _build_sim_plotter(path, view, colormap=colormap, voxel_um=voxel_um)
    if plotter is None:
        return None
    _apply_view_angles(plotter, view, preset_default="iso")
    S = _needed_parallel_scale(plotter)
    plotter.close()
    return S


def _render_instances_3d(
    path: Path,
    view: dict,
    colormap: str = "tab20",
    max_instances: int = 500,
    *,
    voxel_um: float | None = None,
    parallel_scale: float | None = None,
) -> np.ndarray | None:
    scale = 1.0 if voxel_um is None else float(voxel_um)
    plotter = _build_sim_plotter(path, view, colormap=colormap, max_instances=max_instances, voxel_um=scale)
    if plotter is None:
        return None

    if parallel_scale is not None:
        _finalize_parallel_camera(plotter, view, float(parallel_scale), preset_default="iso")
        return _screenshot_plotter(plotter, view)

    plotter.camera_position = "iso"
    try:
        plotter.camera.Azimuth(float(view.get("azimuth", 45)))
        plotter.camera.Elevation(float(view.get("elevation", 25)))
        plotter.camera.Roll(float(view.get("roll", 0)))
        plotter.camera.Zoom(float(view.get("zoom", 1.2)))
    except Exception:
        pass
    return _screenshot_plotter(plotter, view)


def _extract_instance_mask_and_crop(path: Path, instance_label: int, margin: int = 4) -> np.ndarray | None:
    if tifffile is None:
        return None
    if not path.exists():
        return None
    labels = tifffile.imread(path)
    labels = np.asarray(labels)
    labels = np.squeeze(labels)
    if labels.ndim != 3:
        return None

    mask = labels == int(instance_label)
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


def _build_exp_plotter(mask_volume: np.ndarray, view: dict, spacing_um: tuple[float, float, float] | None = None):
    if pv is None:
        return None
    if mask_volume.ndim != 3 or mask_volume.sum() == 0:
        return None
    plotter = pv.Plotter(off_screen=True, window_size=RENDER_WINDOW)
    plotter.set_background("white")
    try:
        mesh = pv.wrap(np.ascontiguousarray(mask_volume)).contour([0.5])
    except Exception:
        plotter.close()
        return None
    if mesh.n_points == 0:
        plotter.close()
        return None
    if spacing_um is not None:
        pts = np.array(mesh.points, dtype=float, copy=True)
        pts *= np.asarray(spacing_um, dtype=float)
        mesh.points = pts
    plotter.add_mesh(mesh, color="#3f7fba", smooth_shading=True, opacity=0.95, specular=0.35)
    return plotter


def _measure_exp_parallel_scale(mask_volume: np.ndarray, view: dict, spacing_um: tuple[float, float, float]) -> float | None:
    plotter = _build_exp_plotter(mask_volume, view, spacing_um=spacing_um)
    if plotter is None:
        return None
    _apply_view_angles(plotter, view, preset_default=view.get("camera_position", "iso"))
    S = _needed_parallel_scale(plotter)
    plotter.close()
    return S


def _render_single_instance_3d(
    mask_volume: np.ndarray,
    view: dict,
    *,
    spacing_um: tuple[float, float, float] | None = None,
    parallel_scale: float | None = None,
) -> np.ndarray | None:
    plotter = _build_exp_plotter(mask_volume, view, spacing_um=spacing_um)
    if plotter is None:
        return None

    if parallel_scale is not None:
        preset = view.get("camera_position", "iso")
        _finalize_parallel_camera(plotter, view, float(parallel_scale), preset_default=preset)
        return _screenshot_plotter(plotter, view)

    cam_preset = view.get("camera_position", "iso")
    plotter.camera_position = cam_preset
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
    return _screenshot_plotter(plotter, view)


def _render_instances_fallback(path: Path, is_sim: bool) -> np.ndarray | None:
    if not path.exists():
        return None
    if tifffile is None and path.suffix.lower() in {".tif", ".tiff"}:
        return None
    mip = _load_mip_image(path, is_sim=is_sim)
    if mip is None:
        return None
    if is_sim:
        return mip
    # For experimental instances, label-like MIP is easier to read with discrete cmap.
    return mip


def _load_group_metrics_exp(dextran: int) -> pd.DataFrame:
    df = pd.read_csv(EXP_DATA_DIR / "group_analysis" / "group_metrics.csv")
    return df[df["Dextran concentration"] == dextran].copy()


def _plot_solidity_single_dextran(ax: plt.Axes, dex: int) -> None:
    """Plot solidity over time for a single dextran condition on *ax*."""
    sim_mean_path = _sim_dir(dex) / "metrics_time_series_mean.csv"
    sim_all_path  = _sim_dir(dex) / "metrics_time_series_all.csv"
    c = DEXTRAN_COLORS[dex]

    if sim_mean_path.exists():
        sim_mean = pd.read_csv(sim_mean_path)
        sim_std = None
        if sim_all_path.exists():
            sim_all = pd.read_csv(sim_all_path)
            sim_std = sim_all.groupby("mcs", as_index=False).std(numeric_only=True)
        sim_time_min = sim_mean["mcs"].to_numpy() / 60.0
        ax.plot(
            sim_time_min,
            sim_mean["solidity"].values,
            color=c,
            linewidth=2.0,
            label="Simulation",
        )
        if sim_std is not None and "solidity" in sim_std.columns:
            std  = sim_std["solidity"].to_numpy()
            mean = sim_mean["solidity"].to_numpy()
            x    = sim_time_min
            ax.fill_between(x, mean - std, mean + std, color=c, alpha=0.15)

    exp = _load_group_metrics_exp(dex)
    if not exp.empty:
        exp_mean = exp.groupby("Time step")["Solidity"].mean()
        exp_std  = exp.groupby("Time step")["Solidity"].std()
        exp_time = (exp_mean.index.to_numpy() + 1) * 30
        ax.plot(
            exp_time,
            exp_mean.to_numpy(),
            linestyle="--",
            linewidth=1.8,
            color=c,
            label="Experiment",
        )
        ax.fill_between(
            exp_time,
            (exp_mean - exp_std).to_numpy(),
            (exp_mean + exp_std).to_numpy(),
            color=c,
            alpha=0.10,
        )

    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Solidity")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)


def _plot_distance_single_dextran(ax: plt.Axes, dex: int) -> None:
    """Plot inter-bacterial distance distribution at 6 h for a single dextran condition on *ax*.

    Mean ± std bands are drawn for both simulation (across runs) and
    experiment (across groups/samples).
    """
    exp_dist_path = EXP_DATA_DIR / "group_analysis" / "group_distance_distributions.csv"
    sim_mean_path = _sim_dir(dex) / "distance_distributions_mean.csv"
    sim_all_path  = _sim_dir(dex) / "distance_distributions_all.csv"
    cfg_path      = _sim_config_path(dex)
    col_color     = DEXTRAN_COLORS[dex]

    exp_cols: list[str]     = []
    exp_centers_um          = np.array([])
    exp_bin_width_um        = 1.0
    exp_dist: pd.DataFrame | None = None

    if exp_dist_path.exists():
        exp_dist       = pd.read_csv(exp_dist_path)
        exp_cols       = [col for col in exp_dist.columns if col.startswith("Distance_")]
        exp_centers_um = np.array(
            [float(re.search(r"Distance_([\d\.]+)", col).group(1)) for col in exp_cols]
        )
        if len(exp_centers_um) > 1:
            exp_bin_width_um = float(exp_centers_um[1] - exp_centers_um[0])

    voxels_per_um = 1.0
    if cfg_path.exists():
        with cfg_path.open("r") as fh:
            cfg = json.load(fh)
        minor = float(cfg["growth_steppable_params"]["minor_length"])
        major = float(cfg["growth_steppable_params"]["initial_major_length"])
        cc3d_cell_volume = (
            0.25 * np.pi * minor**2 * (major - minor) + np.pi * minor**3 / 6.0
        )
        voxels_per_um = np.power(cc3d_cell_volume, 1.0 / 3.0)

    if sim_mean_path.exists():
        sim_mean     = pd.read_csv(sim_mean_path)
        row          = sim_mean[sim_mean["mcs"] == 21600]
        if row.empty:
            idx = (sim_mean["mcs"] - 21600).abs().idxmin()
            row = sim_mean.loc[[idx]]
        closest_mcs  = int(row["mcs"].iloc[0])

        sim_bin_cols = [col for col in sim_mean.columns if col.startswith("bin_")]
        if sim_bin_cols:
            sim_y_mean = row[sim_bin_cols].to_numpy().flatten() * voxels_per_um
            sim_x      = _distance_bin_centers_from_sim(sim_mean) / voxels_per_um
            ax.plot(sim_x, sim_y_mean, color=col_color, linewidth=2.0, label="Simulation")

            # Std across individual runs
            if sim_all_path.exists():
                sim_all  = pd.read_csv(sim_all_path)
                rows_all = sim_all[sim_all["mcs"] == closest_mcs]
                if rows_all.empty:
                    idx      = (sim_all["mcs"] - closest_mcs).abs().idxmin()
                    rows_all = sim_all.loc[[idx]]
                sim_y_std = rows_all[sim_bin_cols].to_numpy().std(axis=0) * voxels_per_um
                ax.fill_between(
                    sim_x,
                    np.maximum(0.0, sim_y_mean - sim_y_std),
                    sim_y_mean + sim_y_std,
                    color=col_color, alpha=0.15,
                )

        if exp_dist is not None and exp_cols and cfg_path.exists():
            exp_sub = exp_dist[exp_dist["Dextran concentration"] == dex]
            exp_row = exp_sub[exp_sub["Time step"] == 11]
            if not exp_row.empty:
                exp_y_mean = exp_row[exp_cols].mean().to_numpy()
                exp_y_std  = exp_row[exp_cols].std().to_numpy()
                exp_x = exp_centers_um
                if exp_y_mean.sum() > 0:
                    norm       = exp_y_mean.sum() * exp_bin_width_um
                    exp_y_mean = exp_y_mean / norm
                    exp_y_std  = exp_y_std  / norm
                ax.plot(exp_x, exp_y_mean, color=col_color, linestyle="--", linewidth=1.8,
                        label="Experiment")
                ax.fill_between(
                    exp_x,
                    np.maximum(0.0, exp_y_mean - exp_y_std),
                    exp_y_mean + exp_y_std,
                    color=col_color, alpha=0.10,
                )

    ax.set_xlabel(r"Voxel-voxel distance ($\mu m$)")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)


def _distance_bin_centers_from_sim(sim_dist_df: pd.DataFrame) -> np.ndarray:
    centers = []
    for c in sim_dist_df.columns:
        if not c.startswith("bin_"):
            continue
        m = re.search(r"bin_\d+_([\d\.]+)", c)
        if m:
            centers.append(float(m.group(1)))
    return np.array(centers)


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    """Add a bold panel label (A, B, …) to the top-left of an axes."""
    ax.text(
        0.03, 0.97, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=12, fontweight="bold",
        color="black",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        zorder=10,
    )


def _build_figure3_mosaic() -> None:
    """Build Figure 3 as a single 4-row × 3-column mosaic (legacy, kept for reference).

    Row 0 : Experimental snapshots (one per dextran condition).
    Row 1 : Simulation snapshots (one per dextran condition).
    Row 2 : Solidity over time (one subplot per dextran condition).
    Row 3 : Inter-bacterial distance distribution (one subplot per dextran condition).
    """
    keys = ["dextran_0", "dextran_1", "dextran_2"]

    fig = plt.figure(figsize=(10.5, 18.0))

    outer_gs = fig.add_gridspec(
        2, 1,
        hspace=0.06,
        height_ratios=[2, 2.6],
    )
    gs_img = outer_gs[0].subgridspec(2, 3, hspace=0.02, wspace=0.30)
    gs_plt = outer_gs[1].subgridspec(2, 3, hspace=0.42, wspace=0.30)

    ax_exp_first: plt.Axes | None = None
    for col, key in enumerate(keys):
        item             = FIGURE3_IMAGE_SELECTION.get(key, {})
        label            = item.get("label", key.replace("dextran_", "") + " wt% dextran")
        exp_path         = _experimental_instance_path(key, item)
        sim_path         = _simulation_snapshot_path(key, item)
        exp_view         = item.get("exp", {}).get("view", {})
        exp_inst_label   = int(item.get("exp", {}).get("instance_label", 1))
        sim_view         = item.get("sim", {}).get("view", {})

        ax_exp = fig.add_subplot(gs_img[0, col])
        ax_sim = fig.add_subplot(gs_img[1, col])
        if ax_exp_first is None:
            ax_exp_first = ax_exp

        exp_img = None
        if exp_path is not None:
            exp_mask = _extract_instance_mask_and_crop(exp_path, exp_inst_label)
            if exp_mask is not None:
                exp_img = _render_single_instance_3d(exp_mask, exp_view)
                if exp_img is None:
                    exp_img = np.max(exp_mask, axis=0)
        if exp_img is not None:
            ax_exp.imshow(exp_img, cmap="magma" if exp_img.ndim == 2 else None)
        else:
            ax_exp.text(0.5, 0.5, f"Missing EXP label {exp_inst_label}\n{exp_path}",
                        ha="center", va="center", fontsize=7, wrap=True)
            ax_exp.set_facecolor("#efefef")

        sim_img = None
        if sim_path is not None:
            sim_img = _render_instances_3d(sim_path, sim_view, colormap="tab20")
            if sim_img is None:
                sim_img = _render_instances_fallback(sim_path, is_sim=True)
        if sim_img is not None:
            ax_sim.imshow(sim_img, cmap="tab20" if sim_img.ndim == 2 else None)
        else:
            ax_sim.text(0.5, 0.5, f"Missing/invalid SIM snapshot\n{sim_path}",
                        ha="center", va="center", fontsize=7, wrap=True)
            ax_sim.set_facecolor("#efefef")

        ax_exp.set_title(label, pad=6, fontsize=11)
        if col == 0:
            ax_exp.set_ylabel("Experiment", fontsize=10, labelpad=8)
            ax_sim.set_ylabel("Simulation", fontsize=10, labelpad=8)
        for ax in (ax_exp, ax_sim):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    for col, dex in enumerate(DEXTRAN_LEVELS):
        ax = fig.add_subplot(gs_plt[0, col])
        _plot_solidity_single_dextran(ax, dex)
        if col == 0:
            ax.set_ylabel("Solidity", fontsize=10, labelpad=8)
        else:
            ax.set_ylabel("")

    for col, dex in enumerate(DEXTRAN_LEVELS):
        ax = fig.add_subplot(gs_plt[1, col])
        _plot_distance_single_dextran(ax, dex)
        if col == 0:
            ax.set_ylabel("Distance\ndistributions", fontsize=10, fontweight="bold", labelpad=8)
        else:
            ax.set_ylabel("")

    _save(fig, "Figure3_legacy")
    plt.close(fig)


def _build_figure6_mosaic(common_scale: bool = True) -> None:
    """Build Figure 7: experimental and simulation 3D snapshots (2 rows × 3 cols).

    Row 0 (A) : Experimental instance segmentation snapshots.
    Row 1 (B) : Simulation CC3D snapshots.

    Each column uses a shared orthographic scale (same µm/pixel for A and B)
    and one scale bar, drawn in the gap between the two panels. Zoom in
    FIGURE3_IMAGE_SELECTION is ignored here; camera angles and flip_vertical
    are preserved.

    common_scale=True (default): one single orthographic scale (the global
    maximum extent over the six panels) is used for all three columns, in both
    rows A and B, and a single 5 µm scale bar is drawn under the first column.
    common_scale=False: each column keeps its own scale (one bar per column).
    """
    keys = ["dextran_0", "dextran_1", "dextran_2"]

    # Explicit axes boxes with the render aspect (900×700) so A and B sit
    # close together with a reserved strip for the shared scale bar.
    fig_w = 10.5
    left_m, right_m = 0.09, 0.995
    gap_w_in = 0.28
    title_in, bar_in = 0.30, 0.40
    bot_m, top_m = 0.08, 0.10
    usable_w = fig_w * (right_m - left_m)
    ax_w_in = (usable_w - 2.0 * gap_w_in) / 3.0
    ax_h_in = ax_w_in * (RENDER_WINDOW[1] / float(RENDER_WINDOW[0]))
    fig_h = bot_m + ax_h_in + bar_in + ax_h_in + title_in + top_m
    fig = plt.figure(figsize=(fig_w, fig_h))

    def _panel_rect(col: int, row: int) -> list[float]:
        # row 0 = experiment (top), row 1 = simulation (bottom)
        x_in = left_m * fig_w + col * (ax_w_in + gap_w_in)
        y_in = (bot_m + ax_h_in + bar_in) if row == 0 else bot_m
        return [x_in / fig_w, y_in / fig_h, ax_w_in / fig_w, ax_h_in / fig_h]

    ax_exp_first: plt.Axes | None = None
    ax_sim_first: plt.Axes | None = None
    axes_exp: list[plt.Axes] = []
    axes_sim: list[plt.Axes] = []
    column_meta: dict[str, dict] = {}

    # --- Pass 1: measure the half-height (µm) each panel needs ---
    needed: dict[str, tuple] = {}
    for key in keys:
        item           = FIGURE3_IMAGE_SELECTION.get(key, {})
        _exp_path      = _experimental_instance_path(key, item)
        _sim_path      = _simulation_snapshot_path(key, item)
        _exp_view      = item.get("exp", {}).get("view", {})
        _exp_label     = int(item.get("exp", {}).get("instance_label", 1))
        _sim_view      = item.get("sim", {}).get("view", {})
        _voxel_um      = _sim_voxel_um(key)
        _exp_mask = _extract_instance_mask_and_crop(_exp_path, _exp_label) if _exp_path is not None else None
        _S_exp = (
            _measure_exp_parallel_scale(_exp_mask, _exp_view, EXP_WRAP_SPACING_UM)
            if _exp_mask is not None else None
        )
        _S_sim = (
            _measure_sim_parallel_scale(_sim_path, _sim_view, _voxel_um)
            if _sim_path is not None else None
        )
        needed[key] = (_exp_mask, _S_exp, _S_sim)
    S_global = max(
        S for (_m, se, ss) in needed.values() for S in (se, ss) if S is not None and S > 0
    )

    # --- Pass 2: render ---
    for col, key in enumerate(keys):
        item           = FIGURE3_IMAGE_SELECTION.get(key, {})
        label          = item.get("label", key.replace("dextran_", "") + " wt% dextran")
        exp_path       = _experimental_instance_path(key, item)
        sim_path       = _simulation_snapshot_path(key, item)
        exp_view       = item.get("exp", {}).get("view", {})
        exp_inst_label = int(item.get("exp", {}).get("instance_label", 1))
        sim_view       = item.get("sim", {}).get("view", {})
        voxel_um       = _sim_voxel_um(key)

        ax_exp = fig.add_axes(_panel_rect(col, 0))
        ax_sim = fig.add_axes(_panel_rect(col, 1))
        axes_exp.append(ax_exp)
        axes_sim.append(ax_sim)

        exp_mask, S_exp, S_sim = needed[key]

        candidates = [S for S in (S_exp, S_sim) if S is not None and S > 0]
        S = max(candidates) if candidates else 1.0
        if common_scale:
            S = S_global

        exp_img = None
        if exp_mask is not None:
            exp_img = _render_single_instance_3d(
                exp_mask, exp_view,
                spacing_um=EXP_WRAP_SPACING_UM,
                parallel_scale=S,
            )
            if exp_img is None:
                exp_img = np.max(exp_mask, axis=0)
        if exp_img is not None:
            ax_exp.imshow(exp_img, cmap="magma" if exp_img.ndim == 2 else None)
        else:
            ax_exp.text(0.5, 0.5, f"Missing EXP label {exp_inst_label}\n{exp_path}",
                        ha="center", va="center", fontsize=7, wrap=True)
            ax_exp.set_facecolor("#efefef")

        sim_img = None
        if sim_path is not None:
            sim_img = _render_instances_3d(
                sim_path, sim_view, colormap="tab20",
                voxel_um=voxel_um, parallel_scale=S,
            )
            if sim_img is None:
                sim_img = _render_instances_fallback(sim_path, is_sim=True)
        if sim_img is not None:
            ax_sim.imshow(sim_img, cmap="tab20" if sim_img.ndim == 2 else None)
        else:
            ax_sim.text(0.5, 0.5, f"Missing/invalid SIM snapshot\n{sim_path}",
                        ha="center", va="center", fontsize=7, wrap=True)
            ax_sim.set_facecolor("#efefef")

        um_per_pixel = 2.0 * float(S) / float(RENDER_WINDOW[1])
        fov_w = um_per_pixel * float(RENDER_WINDOW[0])
        bar_um = _nice_scalebar_um(fov_w)
        column_meta[key] = {
            "parallel_scale_um": float(S),
            "S_exp": None if S_exp is None else float(S_exp),
            "S_sim": None if S_sim is None else float(S_sim),
            "um_per_pixel": float(um_per_pixel),
            "fov_width_um": float(fov_w),
            "fov_height_um": 2.0 * float(S),
            "bar_um": float(bar_um),
            "sim_voxel_um": float(voxel_um),
            "common_scale": bool(common_scale),
            "exp_voxel_xy_um": EXP_VOXEL_XY_UM,
            "exp_voxel_z_um": EXP_VOXEL_Z_UM,
        }
        print(
            f"[Fig7 scale] {key}: ℓ0={voxel_um:.5f} µm/vox  "
            f"S_exp={S_exp} S_sim={S_sim} S={S:.4f} µm  "
            f"µm/px={um_per_pixel:.5f}  FOV={fov_w:.2f}×{2*S:.2f} µm  bar={bar_um:g} µm",
            flush=True,
        )

        ax_exp.set_title(label, pad=6, fontsize=11)
        if col == 0:
            ax_exp.set_ylabel("Experiment", fontsize=10, labelpad=8)
            ax_sim.set_ylabel("Simulation", fontsize=10, labelpad=8)
            ax_exp_first = ax_exp
            ax_sim_first = ax_sim
        for ax in (ax_exp, ax_sim):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.canvas.draw()
    bar_cols = [0] if common_scale else list(range(len(keys)))
    for col in bar_cols:
        key = keys[col]
        meta = column_meta[key]
        if axes_exp[col].images and axes_sim[col].images:
            _draw_shared_scalebar(
                fig, axes_exp[col], axes_sim[col],
                meta["bar_um"], meta["um_per_pixel"],
            )

    for ax, lab in [(ax_exp_first, "A"), (ax_sim_first, "B")]:
        if ax is not None:
            pos = ax.get_position()
            fig.text(
                pos.x0 - 0.04,
                pos.y0 + pos.height + 0.02,
                lab,
                ha="center", va="top",
                fontsize=13, fontweight="bold",
                color="black",
            )

    _save(fig, "Figure7")
    meta_path = OUT_DIR / "Figure7_scalebar_meta.json"
    meta_path.write_text(json.dumps(column_meta, indent=2))
    print(f"[Fig7 scale] wrote {meta_path}", flush=True)
    plt.close(fig)


def _build_figure7_mosaic() -> None:
    """Build Figure 7: solidity and distance distribution plots (2 rows × 3 cols).

    Row 0 (A) : Solidity time series per dextran condition.
    Row 1 (B) : Voxel-voxel distance distributions per dextran condition.
    """
    dextran_titles = ["0 wt% dextran", "1 wt% dextran", "2 wt% dextran"]

    fig = plt.figure(figsize=(10.5, 8.5))
    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35)

    ax_row0_first: plt.Axes | None = None
    ax_row1_first: plt.Axes | None = None

    for col, dex in enumerate(DEXTRAN_LEVELS):
        ax = fig.add_subplot(gs[0, col], sharey=ax_row0_first)
        _plot_solidity_single_dextran(ax, dex)
        ax.set_title(dextran_titles[col], fontsize=11, pad=6)
        if col == 0:
            ax_row0_first = ax
        ax.set_ylabel("Solidity", fontsize=10, labelpad=8)

    for col, dex in enumerate(DEXTRAN_LEVELS):
        ax = fig.add_subplot(gs[1, col], sharey=ax_row1_first)
        _plot_distance_single_dextran(ax, dex)
        if col == 0:
            ax_row1_first = ax
        ax.set_ylabel("Density", fontsize=10, labelpad=8)

    # Draw row labels in figure coordinates, outside and to the left of all axes
    fig.canvas.draw()
    for ax, label in [(ax_row0_first, "A"), (ax_row1_first, "B")]:
        if ax is not None:
            pos = ax.get_position()
            fig.text(
                pos.x0 - 0.07,
                pos.y0 + pos.height,
                label,
                ha="center", va="top",
                fontsize=13, fontweight="bold",
                color="black",
            )

    _save(fig, "Figure8")
    plt.close(fig)


def _require_figure8_inputs() -> None:
    missing: list[Path] = []
    for dex in DEXTRAN_LEVELS:
        for name in ("metrics_time_series_mean.csv", "distance_distributions_mean.csv"):
            p = _sim_dir(dex) / name
            if not p.exists():
                missing.append(p)
        if not _sim_config_path(dex).exists():
            missing.append(_sim_config_path(dex))
    exp_metrics = EXP_DATA_DIR / "group_analysis" / "group_metrics.csv"
    exp_dist = EXP_DATA_DIR / "group_analysis" / "group_distance_distributions.csv"
    for p in (exp_metrics, exp_dist):
        if not p.exists():
            missing.append(p)
    if missing:
        _missing_data_error("Figure 8", missing)


def _require_figure7_inputs() -> None:
    missing: list[Path] = []
    if not EXP_IMAGE_DIR.exists():
        missing.append(EXP_IMAGE_DIR)
    for key in ("dextran_0", "dextran_1", "dextran_2"):
        item = FIGURE3_IMAGE_SELECTION.get(key, {})
        exp_path = _experimental_instance_path(key, item)
        sim_path = _simulation_snapshot_path(key, item)
        if exp_path is None or not Path(exp_path).exists():
            missing.append(exp_path or (EXP_IMAGE_DIR / key))
        if sim_path is None or not Path(sim_path).exists():
            run = int(item.get("sim", {}).get("run", 0))
            mcs = int(item.get("sim", {}).get("snapshot_mcs", 21600))
            missing.append(_sim_dir(key) / f"run_{run}" / "snapshots" / f"snapshot_{mcs:07d}.tiff")
        if not _sim_config_path(key).exists():
            missing.append(_sim_config_path(key))
    if missing:
        _missing_data_error("Figure 7", missing)


def build_simulation_figure(which: str = "all", common_scale: bool = True) -> None:
    _set_pub_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    if which in {"all", "8"}:
        print("Generating Figure 8 (solidity and distance distributions)...")
        _require_figure8_inputs()
        _build_figure7_mosaic()
        print(f"[OK] Figure8 written to: {OUT_DIR}")

    if which in {"all", "7"}:
        print("Generating Figure 7 (experimental and simulation snapshots)...")
        try:
            _require_figure7_inputs()
        except FileNotFoundError as exc:
            if which == "7":
                raise
            errors.append(str(exc))
        else:
            _build_figure6_mosaic(common_scale=common_scale)
            print(f"[OK] Figure7 written to: {OUT_DIR}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figures 7 and 8.")
    parser.add_argument(
        "--only",
        choices=("7", "8", "all"),
        default="all",
        help="Build only Figure 7, only Figure 8, or both (default: both, Figure 8 first).",
    )
    parser.add_argument(
        "--per-column-scale",
        action="store_true",
        help="Figure 7: use a separate scale for each dextran column (old behaviour). "
             "By default one common scale (global max extent) is used for all panels.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Write the figures here instead of figures/output/simulations.",
    )
    args = parser.parse_args()
    if args.out_dir is not None:
        globals()["OUT_DIR"] = args.out_dir.resolve()
    build_simulation_figure(args.only, common_scale=not args.per_column_scale)
