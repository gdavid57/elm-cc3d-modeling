#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Assemble paper-ready figure filenames under figures/output/paper/."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "output"
PAPER = OUT / "paper"
SI_OUT = PAPER / "si"
RHE_DIR = OUT / "rheology"
MIC_DIR = OUT / "microscopy"
SIM_DIR = OUT / "simulations"
SIM_SI_DIR = OUT / "si"


def _copy_pair(src_dir: Path, src_stem: str, dst_dir: Path, dst_stem: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_pdf = src_dir / f"{src_stem}.pdf"
    src_png = src_dir / f"{src_stem}.png"
    if not src_pdf.exists():
        print(f"  Warning: {src_pdf} not found, skipping {dst_stem}")
        return
    shutil.copy(src_pdf, dst_dir / f"{dst_stem}.pdf")
    if src_png.exists():
        shutil.copy(src_png, dst_dir / f"{dst_stem}.png")
    print(f"[OK] {dst_stem} -> {dst_dir}")


def build_figures() -> None:
    sys.path.insert(0, str(ROOT / "figures"))

    print("Step 1: Generating rheology plots (Figures 1 and 2)...")
    from generate_rheology_plots import main as run_rheology_plots
    run_rheology_plots()
    _copy_pair(RHE_DIR, "figure1_main", PAPER, "Figure1")
    _copy_pair(RHE_DIR, "figure2_main", PAPER, "Figure2")

    print("\nStep 2: Generating microscopy plots (Figures 3, 4 and 5)...")
    from generate_microscopy_plots import (
        _require_derived_microscopy,
        _require_microscopy_images,
        build_figure3_DABC,
        build_figure4_IJ,
        build_figure5_FGH,
    )
    _require_derived_microscopy()
    build_figure4_IJ()
    build_figure5_FGH()
    try:
        _require_microscopy_images()
    except FileNotFoundError as exc:
        print(exc)
    else:
        build_figure3_DABC()
        _copy_pair(MIC_DIR, "figure3_main", PAPER, "Figure3")
    _copy_pair(MIC_DIR, "figure4_main", PAPER, "Figure4")
    _copy_pair(MIC_DIR, "figure5_main", PAPER, "Figure5")

    print("\nStep 3: Generating simulation plots (Figures 7 and 8)...")
    from generate_simulation_figures import build_simulation_figure
    try:
        build_simulation_figure("all")
    except SystemExit:
        pass
    for name in ("Figure7", "Figure8"):
        _copy_pair(SIM_DIR, name, PAPER, name)

    print("\nStep 4: Generating microscopy SI mosaics (S2C, S3C, S4C)...")
    try:
        from generate_microscopy_sm_plots import build_microscopy_sm_figures
        build_microscopy_sm_figures()
        SI_OUT.mkdir(parents=True, exist_ok=True)
        for fig_name in ("S2C", "S3C", "S4C"):
            for ext in (".png", ".pdf"):
                src = MIC_DIR / f"Figure{fig_name}{ext}"
                if src.exists():
                    shutil.copy(src, SI_OUT / f"Figure{fig_name}{ext}")
                    print(f"[OK] Figure{fig_name}{ext} -> {SI_OUT}")
    except FileNotFoundError as exc:
        print(exc)

    print("\nStep 5: Assembling rheology SI figures if intermediate PNGs are present...")
    SI_OUT.mkdir(parents=True, exist_ok=True)
    rheology_sm = [
        ("S2A", [f"dextran_0_S{i}.png" for i in range(1, 4)]),
        ("S3A", [f"dextran_1_S{i}.png" for i in range(1, 4)]),
        ("S4A", [f"dextran_2_S{i}.png" for i in range(1, 4)]),
    ]
    for fig_name, filenames in rheology_sm:
        paths = [RHE_DIR / fn for fn in filenames]
        missing = [p for p in paths if not p.exists()]
        if missing:
            for p in missing:
                print(f"  Warning: {p} not found, skipping {fig_name}")
            continue
        imgs = [mpimg.imread(str(p)) for p in paths]
        fig, axes = plt.subplots(3, 1, figsize=(imgs[0].shape[1] / 100, 3 * imgs[0].shape[0] / 100))
        for ax, img in zip(axes, imgs):
            ax.imshow(img)
            ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0, hspace=0.02)
        out_pdf = SI_OUT / f"Figure{fig_name}.pdf"
        fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"[OK] Figure{fig_name} -> {SI_OUT}")

    for fig_name, filename in (
        ("S2B", "dextran_0_lver_plot.png"),
        ("S3B", "dextran_1_lver_plot.png"),
        ("S4B", "dextran_2_lver_plot.png"),
    ):
        src = RHE_DIR / filename
        if not src.exists():
            print(f"  Warning: {src} not found, skipping Figure{fig_name}")
            continue
        img = mpimg.imread(str(src))
        fig, ax = plt.subplots(1, 1, figsize=(img.shape[1] / 100, img.shape[0] / 100))
        ax.imshow(img)
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        fig.savefig(SI_OUT / f"Figure{fig_name}.pdf", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"[OK] Figure{fig_name} -> {SI_OUT}")

    print("\nStep 5b: Generating Figure S2 (strain regime of the creep experiments)...")
    from generate_rheology_sm_plots import main as run_rheology_sm_plots
    run_rheology_sm_plots()
    _copy_pair(RHE_DIR, "FigureS2", SI_OUT, "FigureS2")

    print("\nStep 6: Copying simulation SI figures if present...")
    sm_copies = [
        ("dextran_0/final_3d_renders_combined.pdf", "FigureS2D.pdf"),
        ("dextran_0/solidity_per_run.pdf", "FigureS2E.pdf"),
        ("dextran_0/distance_distribution_per_run.pdf", "FigureS2F.pdf"),
        ("dextran_1/final_3d_renders_combined.pdf", "FigureS3D.pdf"),
        ("dextran_1/solidity_per_run.pdf", "FigureS3E.pdf"),
        ("dextran_1/distance_distribution_per_run.pdf", "FigureS3F.pdf"),
        ("dextran_2/final_3d_renders_combined.pdf", "FigureS4D.pdf"),
        ("dextran_2/solidity_per_run.pdf", "FigureS4E.pdf"),
        ("dextran_2/distance_distribution_per_run.pdf", "FigureS4F.pdf"),
    ]
    for src_rel, dst_name in sm_copies:
        src = SIM_SI_DIR / src_rel
        if src.exists():
            shutil.copy(src, SI_OUT / dst_name)
            print(f"[OK] {src_rel} -> {SI_OUT / dst_name}")
        else:
            print(f"  Warning: {src} not found")


if __name__ == "__main__":
    build_figures()
