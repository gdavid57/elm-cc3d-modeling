#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build README GIFs of the 3D colony-gel evolution.

Two stages:

1. Prepare working copies of the published lambda_shape = 30 configs, changing
   only the snapshot interval (and optionally the random seed).

2. Render one animated GIF per dextran condition from snapshot_XXXXXXX.tiff
   stacks, in the opaque PyVista style of Figures 7 and S2D-S4D. A translucent
   shell around the colony marks the surrounding gel interface. The camera is
   fixed from the last frame so the colony grows in place.

Time mapping: 1 MCS = 1 s.

Launching the three dedicated simulations, on a machine that has the
cellmatmod:cc3d4.6 image. The image's default ``python`` is the conda base
environment, so the commands below (and ``docker/run_simulation.sh``) use
``conda run -n cc3d_compile``. A single run is used here, with the Figure 7
seeds stored in the prepared configs, rather than a 10-run batch:

    python figures/make_readme_gifs.py --prepare-configs

    for DEX in 0 1 2; do
      docker run --rm \
        -e PYTHONUNBUFFERED=1 -e OMP_NUM_THREADS=1 \
        -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
        -v "$PWD":/script_cc3d -w /script_cc3d \
        cellmatmod:cc3d4.6 \
        conda run --no-capture-output -n cc3d_compile python -u \
          model/simulate_gel_bacteria_system.py \
          work/readme_gifs/dextran_${DEX}/default_config.json
    done

    PYVISTA_OFF_SCREEN=1 python figures/make_readme_gifs.py --render

Default seeds are 4 / 4 / 8 for 0 / 1 / 2 wt% dextran. The 0 wt% seed is 4,
chosen for a compact final colony (3D aspect ratio 1.39). Figure 7 used
run 2, which finishes elongated with the current code (aspect 4.78).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figures"))

os.environ.setdefault("PYVISTA_OFF_SCREEN", "1")

try:
    import pyvista as pv  # type: ignore
    pv.OFF_SCREEN = True
except Exception:
    pv = None

try:
    import tifffile  # type: ignore
except Exception:
    tifffile = None

from generate_simulation_figures import (  # noqa: E402
    FIGURE3_IMAGE_SELECTION,
    RENDER_WINDOW,
    _apply_view_angles,
    _camera_basis,
    _cell_surface_mesh,
    _screenshot_plotter,
    _set_clipping,
    _sim_voxel_um,
)

# Snapshot interval used for the README animations. 22 200 MCS / 150 = 148 frames.
# Official published runs used 1 800 MCS (12 frames). At this cadence a 96^3
# TIFF is ~0.86 MB and a 128^3 TIFF is ~2.0 MB, so three runs occupy ~560 MB.
DEFAULT_SNAPSHOT_STEPS = 150
DEFAULT_SEEDS = {0: 4, 1: 4, 2: 8}  # compact 0% seed; Fig. 7 used 2/4/8
DEFAULT_WORK_DIR = ROOT / "work" / "readme_gifs"
DEFAULT_OUTPUT_DIR = ROOT / "docs" / "media"
DEFAULT_WIDTH = 480
DEFAULT_FRAME_MS = 80
DEFAULT_LAST_FRAME_MS = 800
GEL_COLOR = "#d8c7a0"
GEL_OPACITY = 0.22
GEL_DILATE_ITER = 3


def _dex_label(dex: int) -> str:
    return f"{dex} wt% dextran"


def format_sim_time(mcs: int) -> str:
    """Format MCS as a clock label (1 MCS = 1 s)."""
    total = int(mcs)
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours == 0:
        if minutes == 0:
            return f"t = {seconds} s"
        if seconds == 0:
            return f"t = {minutes} min"
        return f"t = {minutes} min {seconds:02d} s"
    if minutes == 0:
        return f"t = {hours} h"
    return f"t = {hours} h {minutes:02d} min"


def snapshot_mcs(path: Path) -> int:
    stem = path.stem  # snapshot_0000150
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else 0


def list_snapshots(folder: Path) -> list[Path]:
    files = sorted(folder.glob("snapshot_*.tiff")) + sorted(folder.glob("snapshot_*.tif"))
    # unique, sorted by MCS
    by_mcs = {snapshot_mcs(p): p for p in files}
    return [by_mcs[k] for k in sorted(by_mcs)]


def prepare_configs(
    work_dir: Path = DEFAULT_WORK_DIR,
    snapshot_steps: int = DEFAULT_SNAPSHOT_STEPS,
    seeds: dict[int, int] | None = None,
) -> list[Path]:
    seeds = seeds or DEFAULT_SEEDS
    written: list[Path] = []
    for dex, seed in seeds.items():
        src = ROOT / "configs" / "published" / "lambda_shape_30" / f"dextran_{dex}" / "default_config.json"
        if not src.exists():
            raise FileNotFoundError(f"Published config not found: {src}")
        cfg = json.loads(src.read_text())
        cfg["growth_steppable_params"]["snapshot_steps"] = int(snapshot_steps)
        cfg["simulation_params"]["random_seed"] = int(seed)
        dest_dir = work_dir / f"dextran_{dex}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "default_config.json"
        dest.write_text(json.dumps(cfg, indent=2) + "\n")
        written.append(dest)
        print(
            f"Wrote {dest.relative_to(ROOT)}  "
            f"(snapshot_steps={snapshot_steps}, random_seed={seed})"
        )
    return written


def _add_gel_interface(plotter, labels: np.ndarray, voxel_um: float) -> None:
    """Translucent shell around the colony, standing in for the neighbouring gel."""
    if pv is None:
        return
    try:
        from scipy.ndimage import binary_dilation, gaussian_filter
        from skimage import measure
    except Exception:
        return

    union = np.asarray(labels) > 0
    if not np.any(union):
        return
    dil = binary_dilation(union, iterations=int(GEL_DILATE_ITER))
    mask = dil.astype(np.float32)
    mask = np.pad(mask, 1, mode="constant")
    mask = gaussian_filter(mask, sigma=1.0)
    try:
        verts, faces, _, _ = measure.marching_cubes(mask, level=0.5)
    except ValueError:
        return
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
        mesh = mesh.smooth_taubin(n_iter=20, pass_band=0.1)
        mesh = mesh.compute_normals(
            point_normals=True,
            cell_normals=False,
            auto_orient_normals=True,
            consistent_normals=True,
            splitting=False,
        )
    except Exception:
        pass
    plotter.add_mesh(
        mesh,
        color=GEL_COLOR,
        opacity=GEL_OPACITY,
        smooth_shading=True,
        show_edges=False,
        ambient=0.30,
        diffuse=0.60,
        specular=0.05,
        # Keep only back faces so the gel forms a cushion behind the
        # colony instead of a film in front of the cells.
        culling="front",
    )


def _build_gif_plotter(
    path: Path,
    voxel_um: float,
    window_size: tuple[int, int],
    *,
    add_gel: bool = True,
    colormap: str = "tab20",
    max_instances: int = 500,
):
    if pv is None or tifffile is None or not path.exists():
        return None
    labels = np.asarray(tifffile.imread(path))
    if labels.ndim != 3:
        labels = np.squeeze(labels)
        if labels.ndim != 3:
            return None
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if ids.size == 0:
        return None
    ids = ids[:max_instances]

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    try:
        plotter.disable_depth_peeling()
    except Exception:
        pass

    if add_gel:
        _add_gel_interface(plotter, labels, voxel_um)

    from matplotlib import pyplot as plt
    cmap = plt.get_cmap(colormap)

    n_rendered = 0
    for i, cell_id in enumerate(ids):
        mesh = _cell_surface_mesh(labels, int(cell_id), voxel_um=voxel_um)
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


def _capture_camera(plotter) -> dict:
    cam = plotter.camera
    return {
        "position": [float(x) for x in cam.position],
        "focal_point": [float(x) for x in cam.focal_point],
        "up": [float(x) for x in cam.up],
        "parallel_scale": float(cam.parallel_scale),
        "clipping_range": tuple(float(x) for x in cam.clipping_range),
    }


def _apply_camera_state(plotter, view: dict, state: dict, *, preset_default: str = "iso") -> None:
    _apply_view_angles(plotter, view, preset_default=preset_default)
    cam = plotter.camera
    cam.focal_point = state["focal_point"]
    cam.position = state["position"]
    cam.up = state["up"]
    cam.parallel_scale = state["parallel_scale"]
    cam.clipping_range = state["clipping_range"]
    _set_clipping(plotter)
    plotter.render()


def _annotate(img: np.ndarray, dex: int, mcs: int) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.fromarray(img)
    if im.mode != "RGB":
        im = im.convert("RGB")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    font_size = max(14, int(round(h * 0.045)))
    font = None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ):
        if Path(candidate).exists():
            try:
                font = ImageFont.truetype(candidate, font_size)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    margin = max(8, int(round(h * 0.03)))
    left = _dex_label(dex)
    right = format_sim_time(mcs)
    def _box(text: str, x_anchor: str) -> None:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if x_anchor == "left":
            x0 = margin
        else:
            x0 = w - margin - tw
        y0 = margin
        pad = max(4, font_size // 5)
        draw.rectangle(
            (x0 - pad, y0 - pad, x0 + tw + pad, y0 + th + pad),
            fill=(255, 255, 255),
        )
        draw.text((x0, y0), text, font=font, fill=(40, 40, 40))

    _box(left, "left")
    _box(right, "right")
    return np.asarray(im)


def _resize_frame(img: np.ndarray, width: int) -> np.ndarray:
    if width <= 0 or img.shape[1] == width:
        return img
    from PIL import Image

    im = Image.fromarray(img)
    h = int(round(im.size[1] * (width / im.size[0])))
    im = im.resize((width, max(h, 1)), Image.Resampling.LANCZOS)
    return np.asarray(im)


def _write_gif(
    frames: list[np.ndarray],
    dest: Path,
    frame_ms: int,
    last_frame_ms: int,
) -> Path:
    from PIL import Image

    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(f).convert("RGB") for f in frames]
    durations = [int(frame_ms)] * (len(pil_frames) - 1) + [int(last_frame_ms)]
    raw = dest.with_suffix(".raw.gif")
    pil_frames[0].save(
        raw,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=False,
        disposal=2,
    )
    optimized = _optimize_gif(raw, dest, frame_ms=frame_ms, last_frame_ms=last_frame_ms)
    if optimized != raw and raw.exists() and raw != dest:
        raw.unlink()
    return optimized


def _gifsicle_bin() -> str | None:
    found = shutil.which("gifsicle")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "gifsicle"
    if fallback.exists():
        return str(fallback)
    return None


def _optimize_gif(src: Path, dest: Path, frame_ms: int, last_frame_ms: int) -> Path:
    gifsicle = _gifsicle_bin()
    if not gifsicle:
        if src != dest:
            shutil.copy2(src, dest)
        print(f"gifsicle not found; left unoptimized GIF at {dest}")
        return dest

    delay = max(1, int(round(frame_ms / 10.0)))  # hundredths of a second
    last_delay = max(1, int(round(last_frame_ms / 10.0)))
    cmd = [
        gifsicle,
        "-O3",
        "--loopcount=0",
        "--colors",
        "128",
        src,
        "-o",
        str(dest),
    ]
    # Prefer a longer hold on the last frame.
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        print(f"gifsicle failed ({exc.stderr or exc}); copying unoptimized GIF")
        if src != dest:
            shutil.copy2(src, dest)
        return dest

    # Re-apply per-frame delays (palette rewrite can drop them).
    try:
        n_frames = int(
            subprocess.check_output([gifsicle, "-I", str(dest)], text=True).split("images")[0].split()[-1]
        )
    except Exception:
        n_frames = 0
    if n_frames >= 2:
        delay_cmd = [gifsicle, "-b", str(dest), f"--delay={delay}", f"#0-{n_frames-2}", f"--delay={last_delay}", f"#{n_frames-1}"]
        subprocess.run(delay_cmd, check=False, capture_output=True, text=True)

    # If still large, try a lossy pass (Ubuntu's gifsicle often supports it).
    size_mb = dest.stat().st_size / (1024 * 1024)
    if size_mb > 8.0:
        lossy = dest.with_suffix(".lossy.gif")
        lossy_cmd = [
            gifsicle,
            "-O3",
            "--lossy=40",
            "--colors",
            "96",
            dest,
            "-o",
            str(lossy),
        ]
        proc = subprocess.run(lossy_cmd, capture_output=True, text=True)
        if proc.returncode == 0 and lossy.exists() and lossy.stat().st_size < dest.stat().st_size:
            lossy.replace(dest)
            print(f"Applied lossy gifsicle pass ({size_mb:.1f} MB -> {dest.stat().st_size/1024/1024:.1f} MB)")
        else:
            if lossy.exists():
                lossy.unlink()
            if proc.returncode != 0:
                print("gifsicle --lossy not available or failed; kept non-lossy file")
    return dest


def _snapshot_aabb_corners(path: Path, voxel_um: float, pad_voxels: float = 0.0) -> np.ndarray | None:
    """Return the 8 AABB corners of occupied voxels, in µm."""
    if tifffile is None or not path.exists():
        return None
    labels = np.asarray(tifffile.imread(path))
    if labels.ndim != 3:
        labels = np.squeeze(labels)
    coords = np.argwhere(labels > 0)
    if coords.size == 0:
        return None
    # snapshot array is (Z, Y, X); meshes are emitted as (x, y, z) * voxel_um
    pts = np.column_stack((coords[:, 2], coords[:, 1], coords[:, 0])).astype(float)
    pts *= float(voxel_um)
    pad = float(pad_voxels) * float(voxel_um)
    mn, mx = pts.min(axis=0) - pad, pts.max(axis=0) + pad
    return np.array(
        [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])],
        dtype=float,
    )


def _camera_from_trajectory(
    snapshots: list[Path],
    view: dict,
    voxel_um: float,
    window_size: tuple[int, int],
    add_gel: bool,
    margin: float = 1.28,
) -> tuple[dict, float]:
    """Lock a parallel camera that fits every snapshot, not just the last one.

    Intermediate colonies are often more elongated than the final packed
    cluster; framing on the last frame alone would crop those instants.
    """
    if pv is None:
        raise RuntimeError("pyvista is required to set the camera")
    pad = GEL_DILATE_ITER if add_gel else 0.0
    corners_list = []
    for path in snapshots:
        corners = _snapshot_aabb_corners(path, voxel_um, pad_voxels=pad)
        if corners is not None:
            corners_list.append(corners)
    if not corners_list:
        raise RuntimeError("No occupied voxels found in the snapshot series")
    all_corners = np.vstack(corners_list)
    center = 0.5 * (all_corners.min(axis=0) + all_corners.max(axis=0))

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    plotter.add_mesh(pv.PolyData(all_corners), opacity=0.0, render=False)
    _apply_view_angles(plotter, view, preset_default="iso")
    cam = plotter.camera
    offset = np.asarray(cam.position, dtype=float) - np.asarray(cam.focal_point, dtype=float)
    if np.linalg.norm(offset) < 1e-9:
        offset = np.array([0.0, 0.0, 1.0], dtype=float)
    cam.focal_point = center.tolist()
    cam.position = (center + offset).tolist()
    fp, right, up = _camera_basis(plotter)
    rel = all_corners - fp
    half_w = float(np.max(np.abs(rel @ right)))
    half_h = float(np.max(np.abs(rel @ up)))
    W, H = window_size
    scale = float(max(half_h, half_w * (H / float(W))) * margin)
    cam.parallel_scale = scale
    _set_clipping(plotter)
    plotter.render()
    state = _capture_camera(plotter)
    plotter.close()
    return state, scale


def render_condition(
    dex: int,
    snapshots: list[Path],
    dest: Path,
    *,
    width: int = DEFAULT_WIDTH,
    frame_ms: int = DEFAULT_FRAME_MS,
    last_frame_ms: int = DEFAULT_LAST_FRAME_MS,
    add_gel: bool = True,
    max_frames: int | None = None,
) -> Path:
    if pv is None or tifffile is None:
        raise RuntimeError("pyvista and tifffile are required to render the README GIFs")
    if not snapshots:
        raise FileNotFoundError(f"No snapshots for dextran_{dex}")
    if max_frames is not None:
        snapshots = snapshots[: int(max_frames)]

    key = f"dextran_{dex}"
    view = dict(FIGURE3_IMAGE_SELECTION[key]["sim"]["view"])
    voxel_um = _sim_voxel_um(key)
    window_size = tuple(RENDER_WINDOW)
    print(
        f"dextran_{dex}: {len(snapshots)} snapshots, voxel={voxel_um:.4f} µm, "
        f"view={view}"
    )
    camera_state, scale = _camera_from_trajectory(
        snapshots, view, voxel_um, window_size, add_gel
    )
    print(f"  locked parallel_scale={scale:.3f} µm from {len(snapshots)} snapshots")

    frames: list[np.ndarray] = []
    for i, path in enumerate(snapshots):
        plotter = _build_gif_plotter(path, voxel_um, window_size, add_gel=add_gel)
        if plotter is None:
            print(f"  skip empty/unreadable {path.name}")
            continue
        _apply_camera_state(plotter, view, camera_state)
        img = _screenshot_plotter(plotter, view)
        if img is None:
            print(f"  skip failed screenshot {path.name}")
            continue
        img = _annotate(img, dex, snapshot_mcs(path))
        img = _resize_frame(img, width)
        frames.append(img)
        if (i + 1) % 10 == 0 or i == 0 or i == len(snapshots) - 1:
            print(f"  rendered {i+1}/{len(snapshots)} {path.name}")

    if not frames:
        raise RuntimeError(f"No frames rendered for dextran_{dex}")
    dest = _write_gif(frames, dest, frame_ms=frame_ms, last_frame_ms=last_frame_ms)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"  wrote {dest}  ({len(frames)} frames, {size_mb:.2f} MB)")
    return dest


def _resolve_snapshot_dir(dex: int, snapshots_root: Path) -> Path:
    candidates = [
        snapshots_root / f"dextran_{dex}" / "snapshots",
        snapshots_root / f"dextran_{dex}" / "run_0" / "snapshots",
    ]
    # Also accept a run_* folder that actually contains snapshots (custom seed).
    run_dirs = sorted((snapshots_root / f"dextran_{dex}").glob("run_*/snapshots"))
    candidates.extend(run_dirs)
    for c in candidates:
        if list_snapshots(c):
            return c
    return candidates[0]


def render_all(
    snapshots_root: Path = DEFAULT_WORK_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    width: int = DEFAULT_WIDTH,
    frame_ms: int = DEFAULT_FRAME_MS,
    last_frame_ms: int = DEFAULT_LAST_FRAME_MS,
    add_gel: bool = True,
    max_frames: int | None = None,
    only: list[int] | None = None,
) -> list[Path]:
    written: list[Path] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    conditions = only or [0, 1, 2]
    for dex in conditions:
        snap_dir = _resolve_snapshot_dir(dex, snapshots_root)
        snaps = list_snapshots(snap_dir)
        if not snaps:
            raise FileNotFoundError(
                f"No snapshot_*.tiff files for dextran {dex} under {snapshots_root}. "
                f"Looked at {snap_dir}"
            )
        dest = output_dir / f"colony_gel_dextran_{dex}.gif"
        written.append(
            render_condition(
                dex,
                snaps,
                dest,
                width=width,
                frame_ms=frame_ms,
                last_frame_ms=last_frame_ms,
                add_gel=add_gel,
                max_frames=max_frames,
            )
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare dense-snapshot configs and render README GIFs."
    )
    parser.add_argument(
        "--prepare-configs",
        action="store_true",
        help="Write work/readme_gifs/dextran_N/default_config.json "
        "(published parameters, denser snapshots).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render GIFs from snapshot folders.",
    )
    parser.add_argument(
        "--snapshot-steps",
        type=int,
        default=DEFAULT_SNAPSHOT_STEPS,
        help=f"Snapshot interval in MCS (default {DEFAULT_SNAPSHOT_STEPS}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Working directory for configs and (by default) snapshots.",
    )
    parser.add_argument(
        "--snapshots-root",
        type=Path,
        default=None,
        help="Root containing dextran_N/snapshots/ (defaults to --work-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the GIF files (default docs/media/).",
    )
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="GIF width in pixels.")
    parser.add_argument("--frame-ms", type=int, default=DEFAULT_FRAME_MS, help="Frame duration in ms.")
    parser.add_argument(
        "--last-frame-ms",
        type=int,
        default=DEFAULT_LAST_FRAME_MS,
        help="Duration of the last frame in ms.",
    )
    parser.add_argument("--no-gel", action="store_true", help="Render only the bacterial colony.")
    parser.add_argument("--max-frames", type=int, default=None, help="Render only the first N frames (debug).")
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        choices=(0, 1, 2),
        help="Restrict rendering to one or more conditions.",
    )
    args = parser.parse_args(argv)

    if not args.prepare_configs and not args.render:
        parser.print_help()
        print("\nNothing to do: pass --prepare-configs and/or --render.")
        return 1

    work_dir = args.work_dir if args.work_dir.is_absolute() else ROOT / args.work_dir
    if args.prepare_configs:
        prepare_configs(work_dir=work_dir, snapshot_steps=args.snapshot_steps)

    if args.render:
        snap_root = args.snapshots_root or work_dir
        if not snap_root.is_absolute():
            snap_root = ROOT / snap_root
        out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
        render_all(
            snapshots_root=snap_root,
            output_dir=out_dir,
            width=args.width,
            frame_ms=args.frame_ms,
            last_frame_ms=args.last_frame_ms,
            add_gel=not args.no_gel,
            max_frames=args.max_frames,
            only=args.only,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
