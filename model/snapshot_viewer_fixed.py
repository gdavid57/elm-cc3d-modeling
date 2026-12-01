#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Interactive 3D Snapshot Viewer — Camera Parameter Finder (fixed copy)
=======================================================================
Load a 3D instance-segmentation TIFF (simulation snapshot or experimental
instance mask) and interactively tune the camera parameters that feed into
FIGURE3_IMAGE_SELECTION["view"] in generate_simulation_figures.py.

This is a corrected copy of snapshot_viewer.py (the original is left untouched).

Fixes vs the original
---------------------
* ``_render_frame`` now resets the camera (``reset_camera()`` + preset) before
  applying azimuth / elevation / roll / zoom.  Those VTK operations are
  incremental; without a reset, zoom (and the view) accumulated whenever the
  same Plotter was reused, so the image stopped matching the sliders.
* The Plotter is created once on the Tk main thread and reused, so slider
  updates stay fast and the view actually refreshes on each change.
* VTK rendering runs on the Tk main thread (mesh building stays in a worker).
  Rendering VTK/OpenGL from a background thread is not reliable.
* The screenshot is copied to a contiguous array *before* any later render
  can overwrite PyVista's framebuffer view (``owndata=False``, negative
  strides).
* The Tk canvas is flushed with ``update_idletasks()`` after a new frame.

Usage
-----
    python snapshot_viewer_fixed.py [path/to/snapshot.tiff]
    python snapshot_viewer_fixed.py --render-to out.png [--azimuth 45 ...] snapshot.tiff
    python snapshot_viewer_fixed.py --selftest snapshot.tiff

Controls
--------
* Browse button  — pick any .tiff file
* Camera base    — starting camera orientation (iso / xy / yz / …)
* Sliders        — azimuth, elevation, roll, zoom (debounced 150 ms)
* Reset          — restore default values
* Copy config    — copy the ready-to-paste dict snippet to the clipboard

Note
----
``generate_simulation_figures._render_instances_3d`` (Fig. 7B, simulations)
always starts from camera_position="iso" and then applies azimuth/elevation/
roll/zoom.  For simulation snapshots, leave the base at "iso" so the preview
matches the published figure.  Experimental panels use camera_position="yz".

Dependencies
------------
    conda run -n cc3d_compile python snapshot_viewer_fixed.py ...
"""

from __future__ import annotations

import argparse
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

# ── Optional heavy imports (checked at runtime) ───────────────────────────────
try:
    import pyvista as pv
except ImportError:
    pv = None  # type: ignore

try:
    import tifffile
except ImportError:
    tifffile = None  # type: ignore

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None  # type: ignore
    ImageTk = None  # type: ignore

# ── Constants ─────────────────────────────────────────────────────────────────
RENDER_W, RENDER_H = 720, 560
MAX_INSTANCES = 200
CAMERA_PRESETS = ["iso", "xy", "xz", "yz", "yx", "zx", "zy"]
DEBOUNCE_MS = 150


# ── Pure rendering helpers ────────────────────────────────────────────────────

def _build_meshes(labels: np.ndarray, max_instances: int = MAX_INSTANCES) -> list:
    """Build PyVista surface meshes from a 3-D integer label array.

    Returns a list of (mesh, rgb_tuple) pairs — one entry per instance.
    """
    ids = np.unique(labels)
    ids = ids[ids > 0][:max_instances]
    cmap = plt.get_cmap("tab20")
    meshes = []
    for i, cid in enumerate(ids):
        mask = (labels == int(cid)).astype(np.uint8)
        if mask.sum() < 8:
            continue
        try:
            mesh = pv.wrap(mask).contour([0.5])
        except Exception:
            continue
        if mesh.n_points == 0:
            continue
        rgb = tuple(int(c * 255) for c in cmap(i % cmap.N)[:3])
        meshes.append((mesh, rgb))
    return meshes


def _make_plotter(meshes: list) -> "pv.Plotter":
    """Create an off-screen plotter with all pre-built meshes added."""
    plotter = pv.Plotter(off_screen=True, window_size=(RENDER_W, RENDER_H))
    plotter.set_background("white")
    for mesh, color in meshes:
        plotter.add_mesh(mesh, color=color, smooth_shading=True,
                         opacity=0.9, specular=0.4)
    return plotter


def _render_frame(
    plotter: "pv.Plotter",
    camera_base: str,
    azimuth: float,
    elevation: float,
    roll: float,
    zoom: float,
) -> np.ndarray:
    """Position the camera absolutely and return a contiguous RGB screenshot.

    VTK's Azimuth / Elevation / Roll / Zoom are incremental.  We therefore
    reset to the named preset on every call so the same parameters always
    produce the same image, including when the Plotter is reused.
    """
    plotter.reset_camera()
    plotter.camera_position = camera_base
    plotter.camera.Azimuth(float(azimuth))
    plotter.camera.Elevation(float(elevation))
    plotter.camera.Roll(float(roll))
    plotter.camera.Zoom(float(zoom))
    plotter.reset_camera_clipping_range()
    plotter.render()
    img = plotter.screenshot(return_img=True)
    return np.ascontiguousarray(np.asarray(img).copy())


# ── Main application ──────────────────────────────────────────────────────────

class SnapshotViewer:
    """Tkinter-based viewer for 3-D TIFF snapshots."""

    _DEFAULTS = dict(camera_base="iso", azimuth=45.0, elevation=25.0,
                     roll=0.0, zoom=1.2)

    def __init__(self, root: tk.Tk, initial_path: Optional[str] = None) -> None:
        self.root = root
        self.root.title("3D Snapshot Viewer — Camera Parameter Finder (fixed)")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._meshes: Optional[list] = None
        self._plotter: Optional["pv.Plotter"] = None
        self._plotter_lock = threading.Lock()
        self._rendering = False
        self._render_pending = False
        self._after_id: Optional[str] = None
        self._render_seq = 0

        # Tk variables
        self.file_var      = tk.StringVar(value="No file loaded")
        self.status_var    = tk.StringVar(value="Open a .tiff file to begin.")
        self.base_var      = tk.StringVar(value=self._DEFAULTS["camera_base"])
        self.azimuth_var   = tk.DoubleVar(value=self._DEFAULTS["azimuth"])
        self.elevation_var = tk.DoubleVar(value=self._DEFAULTS["elevation"])
        self.roll_var      = tk.DoubleVar(value=self._DEFAULTS["roll"])
        self.zoom_var      = tk.DoubleVar(value=self._DEFAULTS["zoom"])

        self._build_ui()

        if initial_path:
            self.root.after(80, lambda: self._load_file(initial_path))

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── Top row: file picker ─────────────────────────────────────
        file_row = tk.Frame(self.root)
        file_row.pack(fill="x", padx=10, pady=(8, 2))

        tk.Label(file_row, text="File:", font=("TkDefaultFont", 10, "bold")
                 ).pack(side="left", padx=(0, 4))
        tk.Entry(file_row, textvariable=self.file_var, width=60,
                 state="readonly", relief="sunken"
                 ).pack(side="left", padx=(0, 6))
        tk.Button(file_row, text="Browse…", width=9,
                  command=self._browse).pack(side="left")

        # ── Render canvas ─────────────────────────────────────────────
        canvas_frame = tk.Frame(self.root, bd=2, relief="sunken")
        canvas_frame.pack(padx=10, pady=6)
        self.canvas = tk.Canvas(canvas_frame, width=RENDER_W, height=RENDER_H,
                                bg="#1a1a2e")
        self.canvas.pack()
        # Placeholder text
        self.canvas.create_text(
            RENDER_W // 2, RENDER_H // 2,
            text="Load a .tiff to see the 3D view",
            fill="#aaaacc", font=("TkDefaultFont", 13, "italic"),
            tags="placeholder",
        )
        self._photo_ref = None  # keep reference to avoid GC
        self._canvas_image_id = None

        # ── Status bar ────────────────────────────────────────────────
        tk.Label(self.root, textvariable=self.status_var, anchor="w",
                 fg="#444466", font=("TkDefaultFont", 9)
                 ).pack(fill="x", padx=10, pady=(0, 4))

        # ── Separator ─────────────────────────────────────────────────
        ttk.Separator(self.root, orient="horizontal").pack(fill="x", padx=10)

        # ── Slider panel ──────────────────────────────────────────────
        ctrl = tk.Frame(self.root, padx=10, pady=6)
        ctrl.pack(fill="x")

        # Camera base combo
        tk.Label(ctrl, text="Camera base:", anchor="e", width=14,
                 font=("TkDefaultFont", 10)
                 ).grid(row=0, column=0, sticky="e", pady=3)
        base_combo = ttk.Combobox(ctrl, textvariable=self.base_var,
                                   values=CAMERA_PRESETS, width=7,
                                   state="readonly")
        base_combo.grid(row=0, column=1, sticky="w", padx=6)
        base_combo.bind("<<ComboboxSelected>>", self._on_slider)

        tk.Label(ctrl, text="(iso = simulation,  yz = experimental)",
                 fg="#888888", font=("TkDefaultFont", 8)
                 ).grid(row=0, column=2, columnspan=2, sticky="w")

        # Sliders
        slider_specs = [
            ("Azimuth",   self.azimuth_var,   -180, 180,  1.0, "°"),
            ("Elevation", self.elevation_var,   -90,  90,  0.5, "°"),
            ("Roll",      self.roll_var,       -180, 180,  1.0, "°"),
            ("Zoom",      self.zoom_var,         0.2,  4.0, 0.05, "×"),
        ]
        self._value_labels: dict[str, tuple] = {}
        for r, (name, var, lo, hi, res, unit) in enumerate(slider_specs, start=1):
            tk.Label(ctrl, text=f"{name}:", anchor="e", width=14,
                     font=("TkDefaultFont", 10)
                     ).grid(row=r, column=0, sticky="e", pady=2)

            slider = tk.Scale(
                ctrl, variable=var, from_=lo, to=hi, resolution=res,
                orient="horizontal", length=420, showvalue=False,
                command=self._on_slider,
                troughcolor="#dde8f0", activebackground="#3366cc",
            )
            slider.grid(row=r, column=1, padx=6, sticky="w")

            lbl = tk.Label(ctrl, text=f"{var.get():>7.2f}{unit}", width=10,
                           anchor="w", font=("Courier", 11, "bold"),
                           fg="#003399")
            lbl.grid(row=r, column=2, sticky="w")
            self._value_labels[name] = (lbl, var, unit)

        # ── Action row ────────────────────────────────────────────────
        act_row = tk.Frame(self.root, padx=10)
        act_row.pack(fill="x", pady=(4, 2))

        tk.Button(act_row, text="↺  Reset defaults", width=16,
                  command=self._reset_defaults,
                  relief="groove", bg="#f0f0f0"
                  ).pack(side="left", padx=(0, 8))
        tk.Button(act_row, text="📋  Copy config to clipboard", width=26,
                  command=self._copy_config,
                  font=("TkDefaultFont", 10, "bold"),
                  bg="#e0eaff", relief="groove"
                  ).pack(side="left")

        # ── Config output text box ────────────────────────────────────
        self.cfg_box = tk.Text(self.root, height=4, font=("Courier", 10),
                               bg="#f7f7fc", relief="sunken", bd=1,
                               state="disabled", padx=6, pady=4)
        self.cfg_box.pack(fill="x", padx=10, pady=(4, 10))
        self._refresh_config_box()

    # ── Event handlers ────────────────────────────────────────────────────────

    def _browse(self) -> None:
        path = filedialog.askopenfilename(
            title="Select 3D instance-segmentation TIFF",
            filetypes=[("TIFF", "*.tiff *.tif"), ("All files", "*.*")],
        )
        if path:
            self._load_file(path)

    def _discard_plotter(self) -> None:
        if self._plotter is not None:
            try:
                self._plotter.close()
            except Exception:
                pass
            self._plotter = None

    def _on_close(self) -> None:
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._discard_plotter()
        self.root.destroy()

    def _load_file(self, path: str) -> None:
        if not Path(path).exists():
            messagebox.showerror("File not found", path)
            return

        self.file_var.set(path)
        self.status_var.set("⏳  Loading TIFF and building 3D meshes…")
        self.root.update_idletasks()

        def _worker() -> None:
            try:
                raw = tifffile.imread(path)
                labels = np.asarray(raw).squeeze()
                if labels.ndim != 3:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Dimension error",
                        f"Expected a 3-D array, got shape {labels.shape}.\n"
                        "Make sure the TIFF is a volumetric label file."
                    ))
                    return

                meshes = _build_meshes(labels)
                if not meshes:
                    self.root.after(0, lambda: messagebox.showerror(
                        "Empty scene",
                        "No valid instances found (all labels ≤ 0 or too small)."
                    ))
                    return

                def _on_loaded(m=meshes, n=len(meshes), fname=Path(path).name) -> None:
                    with self._plotter_lock:
                        self._discard_plotter()
                        self._meshes = m
                        self._rendering = False
                        self._render_pending = False
                    self.status_var.set(
                        f"✅  {fname}  —  {n} instance(s) loaded. "
                        "Adjust sliders to find the camera."
                    )
                    self._schedule_render()

                self.root.after(0, _on_loaded)

            except Exception as exc:
                err = str(exc)
                self.root.after(0, lambda e=err: messagebox.showerror("Load error", e))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_slider(self, _=None) -> None:
        """Called whenever any slider or the base combo changes."""
        # Refresh numeric labels immediately — no need to wait for render
        for name, (lbl, var, unit) in self._value_labels.items():
            lbl.config(text=f"{var.get():>7.2f}{unit}")
        self._refresh_config_box()
        self._schedule_render()

    def _schedule_render(self, delay: int = DEBOUNCE_MS) -> None:
        """Cancel any pending render and schedule a fresh one after `delay` ms."""
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self._after_id = self.root.after(delay, self._fire_render)

    def _ensure_plotter(self, meshes: list) -> "pv.Plotter":
        """Create the off-screen Plotter once, on the Tk thread, and reuse it."""
        if self._plotter is None:
            self._plotter = _make_plotter(meshes)
        return self._plotter

    def _fire_render(self) -> None:
        """Render on the Tk main thread if no render is currently in progress."""
        self._after_id = None  # consumed — must be cleared before any early return

        with self._plotter_lock:
            if self._meshes is None:
                return
            if self._rendering:
                self._render_pending = True
                return
            self._rendering = True
            self._render_pending = False
            meshes = self._meshes

        base = self.base_var.get()
        az   = self.azimuth_var.get()
        el   = self.elevation_var.get()
        ro   = self.roll_var.get()
        zm   = self.zoom_var.get()
        self._render_seq += 1
        seq = self._render_seq

        self.status_var.set("🎨  Rendering…")
        self.root.update_idletasks()

        try:
            plotter = self._ensure_plotter(meshes)
            img = _render_frame(plotter, base, az, el, ro, zm)
            if seq == self._render_seq:
                self._show_frame(img, az, el, ro, zm)
        except Exception as exc:
            self.status_var.set(f"Render error: {exc}")
        finally:
            with self._plotter_lock:
                self._rendering = False
                pending = self._render_pending
                self._render_pending = False
            if pending:
                self.root.after(0, self._fire_render)

    def _show_frame(self, arr: np.ndarray,
                    az: float, el: float, ro: float, zm: float) -> None:
        img = Image.fromarray(arr).resize(
            (RENDER_W, RENDER_H), Image.LANCZOS
        )
        photo = ImageTk.PhotoImage(img)
        self.canvas.delete("placeholder")
        if self._canvas_image_id is None:
            self._canvas_image_id = self.canvas.create_image(
                0, 0, anchor="nw", image=photo, tags="rendered_frame"
            )
        else:
            self.canvas.itemconfig(self._canvas_image_id, image=photo)
        self._photo_ref = photo  # prevent GC
        self.canvas.update_idletasks()
        self.status_var.set(
            f"Az {az:+.1f}°   El {el:+.1f}°   Roll {ro:+.1f}°   Zoom {zm:.2f}×   —   ready"
        )

    # ── Config box + clipboard ────────────────────────────────────────────────

    def _refresh_config_box(self) -> None:
        base = self.base_var.get()
        az   = self.azimuth_var.get()
        el   = self.elevation_var.get()
        ro   = self.roll_var.get()
        zm   = self.zoom_var.get()
        txt = (
            f'"view": {{\n'
            f'    "camera_position": "{base}",\n'
            f'    "azimuth": {az:.1f},  "elevation": {el:.1f},\n'
            f'    "roll": {ro:.1f},  "zoom": {zm:.2f}\n'
            f'}}'
        )
        self.cfg_box.config(state="normal")
        self.cfg_box.delete("1.0", "end")
        self.cfg_box.insert("1.0", txt)
        self.cfg_box.config(state="disabled")

    def _copy_config(self) -> None:
        base = self.base_var.get()
        az   = self.azimuth_var.get()
        el   = self.elevation_var.get()
        ro   = self.roll_var.get()
        zm   = self.zoom_var.get()
        snippet = (
            f'"view": {{"camera_position": "{base}", '
            f'"azimuth": {az:.1f}, "elevation": {el:.1f}, '
            f'"roll": {ro:.1f}, "zoom": {zm:.2f}}}'
        )
        self.root.clipboard_clear()
        self.root.clipboard_append(snippet)
        self.status_var.set("✅  Config copied to clipboard!")

    def _reset_defaults(self) -> None:
        d = self._DEFAULTS
        self.base_var.set(d["camera_base"])
        self.azimuth_var.set(d["azimuth"])
        self.elevation_var.set(d["elevation"])
        self.roll_var.set(d["roll"])
        self.zoom_var.set(d["zoom"])
        self._on_slider()


# ── Headless helpers / entry point ────────────────────────────────────────────

def _check_deps(need_tk: bool = True) -> bool:
    missing = []
    if pv is None:
        missing.append("pyvista   →   pip install pyvista")
    if tifffile is None:
        missing.append("tifffile  →   pip install tifffile")
    if need_tk and ImageTk is None:
        missing.append("Pillow    →   pip install Pillow")
    if missing:
        print("Missing dependencies:\n  " + "\n  ".join(missing))
        return False
    return True


def _load_meshes(path: str) -> list:
    raw = tifffile.imread(path)
    labels = np.asarray(raw).squeeze()
    if labels.ndim != 3:
        raise ValueError(f"Expected a 3-D array, got shape {labels.shape}")
    meshes = _build_meshes(labels)
    if not meshes:
        raise ValueError("No valid instances found (all labels ≤ 0 or too small).")
    return meshes


def render_to_file(
    tiff_path: str,
    out_path: str,
    camera_base: str = "iso",
    azimuth: float = 45.0,
    elevation: float = 25.0,
    roll: float = 0.0,
    zoom: float = 1.2,
) -> Path:
    """Headless single-frame render (no Tk window)."""
    if Image is None:
        raise RuntimeError("Pillow is required to write the PNG")
    meshes = _load_meshes(tiff_path)
    plotter = _make_plotter(meshes)
    try:
        img = _render_frame(plotter, camera_base, azimuth, elevation, roll, zoom)
    finally:
        plotter.close()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(dest)
    return dest


def selftest(tiff_path: str) -> int:
    """Headless regression test of camera reset and screenshot ownership."""
    meshes = _load_meshes(tiff_path)
    plotter = _make_plotter(meshes)
    try:
        a = _render_frame(plotter, "iso", 45, 25, 0, 1.2)
        b = _render_frame(plotter, "iso", 45, 25, 0, 1.2)
        c = _render_frame(plotter, "iso", 45, 25, 0, 2.0)
        d = _render_frame(plotter, "iso", 45, 25, 0, 1.2)
        e = _render_frame(plotter, "iso", 0, 25, 0, 1.2)
        f = _render_frame(plotter, "iso", 45, 25, 0, 1.2)
    finally:
        plotter.close()

    def mad(x, y) -> float:
        return float(np.abs(x.astype(float) - y.astype(float)).mean())

    checks = {
        "screenshot is contiguous with owndata": a.flags.c_contiguous and a.flags.owndata,
        "same params twice are identical": np.array_equal(a, b),
        "zoom 1.2 vs 2.0 differs": mad(a, c) > 1.0,
        "after zoom 2.0, 1.2 is restored": np.array_equal(a, d),
        "azimuth 45 vs 0 differs": mad(a, e) > 1.0,
        "after azimuth 0, 45 is restored": np.array_equal(a, f),
        "image is not blank": int(a.max()) > int(a.min()),
    }
    # Compare reused plotter against a fresh one
    fresh = _make_plotter(meshes)
    try:
        g = _render_frame(fresh, "iso", 45, 25, 0, 1.2)
    finally:
        fresh.close()
    checks["reused plotter matches fresh plotter"] = np.array_equal(a, g)

    ok = True
    for name, passed in checks.items():
        status = "OK " if passed else "FAIL"
        print(f"  [{status}] {name}")
        ok = ok and bool(passed)
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive 3D snapshot viewer (camera parameter finder)."
    )
    parser.add_argument("tiff", nargs="?", help="Path to a 3D instance-segmentation TIFF")
    parser.add_argument("--render-to", metavar="PNG", help="Headless render to this PNG and exit")
    parser.add_argument("--selftest", action="store_true", help="Headless camera-reset regression test")
    parser.add_argument("--camera-base", default="iso", choices=CAMERA_PRESETS)
    parser.add_argument("--azimuth", type=float, default=45.0)
    parser.add_argument("--elevation", type=float, default=25.0)
    parser.add_argument("--roll", type=float, default=0.0)
    parser.add_argument("--zoom", type=float, default=1.2)
    args = parser.parse_args()

    if args.selftest:
        if not _check_deps(need_tk=False):
            sys.exit(1)
        if not args.tiff:
            parser.error("--selftest requires a TIFF path")
        sys.exit(selftest(args.tiff))

    if args.render_to:
        if not _check_deps(need_tk=False):
            sys.exit(1)
        if not args.tiff:
            parser.error("--render-to requires a TIFF path")
        dest = render_to_file(
            args.tiff, args.render_to, args.camera_base,
            args.azimuth, args.elevation, args.roll, args.zoom,
        )
        print(f"Wrote {dest}")
        return

    if not _check_deps(need_tk=True):
        sys.exit(1)

    root = tk.Tk()
    SnapshotViewer(root, initial_path=args.tiff)
    root.mainloop()


if __name__ == "__main__":
    main()
