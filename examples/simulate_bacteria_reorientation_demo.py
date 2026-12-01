#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Minimal CompuCell3D demo for BacteriaShapeBis orientation realignment.

The simulation places one 20 x 10 bacillus in a 24 x 24 x 12 lattice, with an
initial target axis tilted toward the thin z dimension. Because this target
orientation is geometrically constrained by the shallow box, BacteriaShapeBis
periodically recomputes the actual principal axis from the inertia tensor and
realigns the target spherocylinder.

In the full simulations, BacteriaShapeBis triggers this realignment after a
given number of accepted voxel-copy events. In this deliberately tiny and almost
static demonstrator, accepted copy events can be too rare to make the mechanism
visible, so the script calls the same updateOrientation(cell) method at a fixed
MCS interval.

Outputs:
  - before.tiff, middle.tiff and after.tiff 3D snapshots of the cell label field
  - orientation_timeseries.csv with target-axis angles through time
  - before.png, middle.png and after.png PyVista renders in render mode
"""

import argparse
import csv
import os
import shutil
import sys

import numpy as np
from skimage.io import imsave

try:
    from cc3d import CompuCellSetup
    from cc3d.core.PySteppables import SteppableBasePy
    from cc3d.core.XMLUtils import ElementCC3D
    from cc3d.cpp import CompuCellExtraModules
except ImportError:
    CompuCellSetup = None
    ElementCC3D = None
    CompuCellExtraModules = None

    class SteppableBasePy:
        def __init__(self, frequency=1):
            self.frequency = frequency


DIMENSIONS = {"x": 40, "y": 40, "z": 12}
MAJOR_LENGTH = 30.0
MINOR_LENGTH = 10.0
LAMBDA_SHAPE = 15.0
ROTATION_CRITERION = 1000
TOTAL_STEPS = 600
LOG_FREQ = 25
REORIENTATION_FREQ = 25
RANDOM_SEED = 7


def parse_axis(axis_text):
    parts = [float(part.strip()) for part in axis_text.split(",")]
    if len(parts) != 3:
        raise ValueError("Axis must contain three comma-separated values.")
    axis = np.array(parts, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("Axis vector must be non-zero.")
    return axis / norm


def configure_simulation(dimensions, steps, random_seed):
    if ElementCC3D is None or CompuCellSetup is None:
        raise RuntimeError("CC3D is required for the 'simulate' command.")

    cc3d = ElementCC3D("CompuCell3D", {"Version": "4.6.0"})

    meta = cc3d.ElementCC3D("Metadata")
    meta.ElementCC3D("NumberOfProcessors", {}, 1)
    meta.ElementCC3D("DebugOutputFrequency", {}, 100)

    potts = cc3d.ElementCC3D("Potts")
    potts.ElementCC3D("Dimensions", dimensions)
    potts.ElementCC3D("Steps", {}, int(steps))
    potts.ElementCC3D("Temperature", {}, 1.0)
    potts.ElementCC3D("NeighborOrder", {}, 1)
    potts.ElementCC3D("RandomSeed", {}, int(random_seed))

    celltype = cc3d.ElementCC3D("Plugin", {"Name": "CellType"})
    celltype.ElementCC3D("CellType", {"TypeId": 0, "TypeName": "Medium"})
    celltype.ElementCC3D("CellType", {"TypeId": 1, "TypeName": "ECOLI"})

    # BacteriaShapeBis needs these trackers to compute COM and inertia tensors.
    cc3d.ElementCC3D("Plugin", {"Name": "CenterOfMass"})
    cc3d.ElementCC3D("Plugin", {"Name": "MomentOfInertia"})
    cc3d.ElementCC3D("Plugin", {"Name": "NeighborTracker"})

    bact = cc3d.ElementCC3D("Plugin", {"Name": "BacteriaShapeBis"})
    bact.ElementCC3D("RotationCriterion", {}, int(ROTATION_CRITERION))
    bact.ElementCC3D("RotationAmplitude", {}, 0.0)
    bact.ElementCC3D("TranslationAmplitude", {}, 0.0)
    bact.ElementCC3D("LambdaShape", {}, float(LAMBDA_SHAPE))
    bact.ElementCC3D("AllowBackward", {}, False)

    CompuCellSetup.set_simulation_xml_description(cc3d)


class TiltedBacillusInitializer(SteppableBasePy):
    def __init__(self, initial_axis, major_length, minor_length, frequency=1):
        super().__init__(frequency)
        self.initial_axis = np.array(initial_axis, dtype=float)
        self.major_length = float(major_length)
        self.minor_length = float(minor_length)

    def start(self):
        bacteria_plugin = CompuCellExtraModules.getBacteriaShapeBisPlugin()
        cell = self.new_cell(self.ECOLI)

        center = np.array(
            [(self.dim.x - 1) / 2.0, (self.dim.y - 1) / 2.0, (self.dim.z - 1) / 2.0],
            dtype=float,
        )
        radius = self.minor_length / 2.0
        half_length = self.major_length / 2.0
        axis = self.initial_axis / np.linalg.norm(self.initial_axis)

        # Deliberately initialise a tilted spherocylinder. Voxels falling outside
        # the shallow z dimension are omitted, creating the geometrical constraint.
        for x in range(self.dim.x):
            for y in range(self.dim.y):
                for z in range(self.dim.z):
                    rel = np.array([x, y, z], dtype=float) - center
                    axial = float(np.dot(rel, axis))
                    radial2 = float(np.dot(rel, rel) - axial * axial)
                    inside_cylinder = abs(axial) <= (half_length - radius) and radial2 <= radius * radius
                    cap_offset = abs(axial) - (half_length - radius)
                    inside_cap = cap_offset > 0 and cap_offset * cap_offset + radial2 <= radius * radius
                    if inside_cylinder or inside_cap:
                        self.cell_field[x, y, z] = cell

        bacteria_plugin.setMajorAxisLength(cell, self.major_length)
        bacteria_plugin.setMinorAxisLength(cell, self.minor_length)
        bacteria_plugin.setAxis(cell, axis[0], axis[1], axis[2])

        print(
            "[MCS 0] Initial tilted bacillus: "
            f"volume={cell.volume}, axis=({axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}), "
            f"major={self.major_length}, minor={self.minor_length}"
        )


class ReorientationReporter(SteppableBasePy):
    def __init__(self, output_dir, log_frequency, reorientation_frequency, middle_mcs, frequency=1):
        super().__init__(frequency)
        self.snapshot_dir = output_dir
        self.log_frequency = int(log_frequency)
        self.reorientation_frequency = int(reorientation_frequency)
        self.middle_mcs = int(middle_mcs)
        self.bacteria_plugin = None
        self.csv_path = None
        self.realignment_event = False
        self.middle_saved = False

    def start(self):
        self.bacteria_plugin = CompuCellExtraModules.getBacteriaShapeBisPlugin()
        if os.path.exists(self.snapshot_dir):
            shutil.rmtree(self.snapshot_dir)
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self.csv_path = os.path.join(self.snapshot_dir, "orientation_timeseries.csv")
        self._write_header()
        self._record(0)
        self._snapshot("before")

    def step(self, mcs):
        self.realignment_event = False
        if self.reorientation_frequency > 0 and mcs > 0 and mcs % self.reorientation_frequency == 0:
            self._realign_orientation(mcs)
        self._record(mcs)
        if not self.middle_saved and mcs >= self.middle_mcs:
            self._snapshot("middle")
            self.middle_saved = True

    def finish(self):
        if not self.middle_saved:
            self._snapshot("middle")
        self._snapshot("after")

    def _write_header(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "mcs",
                "volume",
                "xCOM",
                "yCOM",
                "zCOM",
                "axis_x",
                "axis_y",
                "axis_z",
                "theta_xy_deg",
                "phi_z_deg",
                "realignment_event",
            ])

    def _realign_orientation(self, mcs):
        cells = list(self.cell_list)
        if not cells:
            return
        cell = cells[0]
        before = (
            float(self.bacteria_plugin.getAxisX(cell)),
            float(self.bacteria_plugin.getAxisY(cell)),
            float(self.bacteria_plugin.getAxisZ(cell)),
        )
        self.bacteria_plugin.updateOrientation(cell)
        after = (
            float(self.bacteria_plugin.getAxisX(cell)),
            float(self.bacteria_plugin.getAxisY(cell)),
            float(self.bacteria_plugin.getAxisZ(cell)),
        )
        self.realignment_event = True
        print(
            f"[MCS {mcs}] orientation update: "
            f"({before[0]:.3f}, {before[1]:.3f}, {before[2]:.3f}) -> "
            f"({after[0]:.3f}, {after[1]:.3f}, {after[2]:.3f})"
        )

    def _record(self, mcs):
        cells = list(self.cell_list)
        if not cells:
            return
        cell = cells[0]
        ax = float(self.bacteria_plugin.getAxisX(cell))
        ay = float(self.bacteria_plugin.getAxisY(cell))
        az = float(self.bacteria_plugin.getAxisZ(cell))
        theta = np.degrees(np.arctan2(ay, ax))
        phi = np.degrees(np.arctan2(az, np.sqrt(ax * ax + ay * ay)))

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                int(mcs),
                int(cell.volume),
                float(cell.xCOM),
                float(cell.yCOM),
                float(cell.zCOM),
                ax,
                ay,
                az,
                theta,
                phi,
                int(self.realignment_event),
            ])

        if self.log_frequency > 0 and mcs % self.log_frequency == 0:
            print(
                f"[MCS {mcs}] volume={cell.volume}, "
                f"axis=({ax:.3f}, {ay:.3f}, {az:.3f}), "
                f"theta_xy={theta:.1f} deg, phi_z={phi:.1f} deg"
            )

    def _snapshot(self, name):
        labels = np.zeros((self.dim.z, self.dim.y, self.dim.x), dtype=np.uint16)
        for z in range(self.dim.z):
            for y in range(self.dim.y):
                for x in range(self.dim.x):
                    cell = self.cell_field[x, y, z]
                    if cell is not None:
                        labels[z, y, x] = cell.id

        path = os.path.join(self.snapshot_dir, f"{name}.tiff")
        imsave(path, labels, check_contrast=False)
        print(f"Saved {name} snapshot: {path}")


def cell_surface_mesh(img_3d, cell_id):
    import pyvista as pv
    from skimage import measure

    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:
        gaussian_filter = None

    mask = (img_3d == cell_id).astype(np.float32)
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
    ))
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


def render_snapshot(tiff_path, output_path, size=900, show_axes=False):
    import pyvista as pv
    from skimage.io import imread

    pv.OFF_SCREEN = True
    labels = np.squeeze(imread(tiff_path))
    if labels.ndim != 3:
        raise ValueError(f"Expected a 3D TIFF stack, got shape {labels.shape}.")

    plotter = pv.Plotter(off_screen=True, window_size=(size, size))
    plotter.set_background("white")

    cell_ids = [int(cell_id) for cell_id in np.unique(labels) if cell_id != 0]
    colors = [(0.27, 0.51, 0.94), (0.94, 0.31, 0.27), (0.31, 0.82, 0.39)]
    for idx, cell_id in enumerate(cell_ids):
        mesh = cell_surface_mesh(labels, cell_id)
        if mesh is None or mesh.n_cells == 0:
            continue
        plotter.add_mesh(
            mesh,
            color=colors[idx % len(colors)],
            smooth_shading=True,
            show_edges=False,
            ambient=0.25,
            diffuse=0.80,
            specular=0.40,
            specular_power=25,
        )

    nz, ny, nx = labels.shape
    add_domain_guides(plotter, nx, ny, nz, show_axes=show_axes)
    set_reorientation_camera(plotter, nx, ny, nz)
    plotter.screenshot(output_path)
    plotter.close()
    print(f"Saved 3D render: {output_path}")


def add_domain_guides(plotter, nx, ny, nz, show_axes=False):
    import pyvista as pv

    bounds = (0, nx, 0, ny, 0, nz)

    # Invisible anchor keeps the camera framed on the full simulation box.
    plotter.add_mesh(pv.Box(bounds=bounds), opacity=0.0)

    # The two z planes are the relevant constraint for this demo: the bacillus
    # starts tilted toward the thin direction and then realigns inside this slab.
    for z in (0, nz):
        plane = pv.Plane(
            center=(nx / 2.0, ny / 2.0, z),
            direction=(0, 0, 1),
            i_size=nx,
            j_size=ny,
            i_resolution=1,
            j_resolution=1,
        )
        plotter.add_mesh(
            plane,
            color=(0.72, 0.72, 0.72),
            opacity=0.10,
            show_edges=False,
            pickable=False,
        )

    corners = [
        (0, 0, 0), (nx, 0, 0), (nx, ny, 0), (0, ny, 0),
        (0, 0, nz), (nx, 0, nz), (nx, ny, nz), (0, ny, nz),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        plotter.add_mesh(
            pv.Line(corners[i], corners[j]),
            color=(0.25, 0.25, 0.25),
            line_width=3,
            pickable=False,
        )

    # Highlight the shallow z limits without hiding the cell.
    z_edges = edges[:8]
    for i, j in z_edges:
        plotter.add_mesh(
            pv.Line(corners[i], corners[j]),
            color=(0.05, 0.05, 0.05),
            line_width=5,
            pickable=False,
        )

    if show_axes:
        plotter.add_axes(
            line_width=8,
            labels_off=False,
            viewport=(0.0, 0.0, 0.34, 0.34),
        )


def set_reorientation_camera(plotter, nx, ny, nz):
    focal = (nx / 2.0, ny / 2.0, nz / 2.0)
    # Oblique view from the side and above: x remains readable while z thickness
    # is visible, making the confinement planes explicit.
    position = (nx * 2.2, -ny * 2.9, nz * 3.2)
    plotter.camera_position = (position, focal, (0, 0, 1))
    plotter.camera.zoom(1.12)


def run_simulation(args):
    if CompuCellSetup is None:
        raise RuntimeError("CC3D is required for the 'simulate' command.")

    initial_axis = parse_axis(args.initial_axis)
    configure_simulation(DIMENSIONS, args.steps, args.seed)
    CompuCellSetup.register_steppable(
        steppable=TiltedBacillusInitializer(
            initial_axis=initial_axis,
            major_length=MAJOR_LENGTH,
            minor_length=MINOR_LENGTH,
        )
    )
    CompuCellSetup.register_steppable(
        steppable=ReorientationReporter(
            output_dir=args.output_dir,
            log_frequency=args.log_freq,
            reorientation_frequency=args.reorientation_freq,
            middle_mcs=max(1, args.steps // 15),
        )
    )
    CompuCellSetup.run()


def run_render(args):
    os.makedirs(args.output_dir, exist_ok=True)
    for name in ("before", "middle", "after"):
        render_snapshot(
            os.path.join(args.input_dir, f"{name}.tiff"),
            os.path.join(args.output_dir, f"{name}.png"),
            size=args.size,
            show_axes=(name == "before"),
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description="Minimal BacteriaShapeBis reorientation demo for Figure 6C."
    )
    subparsers = parser.add_subparsers(dest="command")

    simulate = subparsers.add_parser("simulate", help="Run CC3D and save before/middle/after TIFF snapshots.")
    simulate.add_argument("--output-dir", default="./bacteria_reorientation_demo/")
    simulate.add_argument("--steps", type=int, default=TOTAL_STEPS)
    simulate.add_argument("--log-freq", type=int, default=LOG_FREQ)
    simulate.add_argument("--snapshot-freq", type=int, dest="log_freq", help=argparse.SUPPRESS)
    simulate.add_argument("--reorientation-freq", type=int, default=REORIENTATION_FREQ)
    simulate.add_argument("--seed", type=int, default=RANDOM_SEED)
    simulate.add_argument("--initial-axis", default="1,0,1", help="Initial tilted target axis ax,ay,az.")
    simulate.set_defaults(func=run_simulation)

    render = subparsers.add_parser("render", help="Render before/middle/after TIFF snapshots as PyVista PNGs.")
    render.add_argument("--input-dir", default="./bacteria_reorientation_demo/")
    render.add_argument("--output-dir", default=None)
    render.add_argument("--size", type=int, default=900)
    render.set_defaults(func=run_render)

    return parser


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in {"simulate", "render", "-h", "--help"}:
        sys.argv.insert(1, "simulate")

    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["simulate"])
    if getattr(args, "output_dir", None) is None:
        args.output_dir = args.input_dir
    args.func(args)


if __name__ == "__main__":
    main()
