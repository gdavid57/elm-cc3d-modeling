#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Generate publication-ready plots from data/derived/rheology CSV outputs.

Inputs (expected in data/derived/rheology):
  - dextran_*_creep_recovery.csv  (Zener params + R2 for models)
  - dextran_*_amplitude_sweep.csv (storage/loss moduli)
  - Recovery_Components_by_hand.csv         (recovery components by dextran)

Outputs:
  - figures/output/rheology/*.png and *.pdf
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent  # Project root
RESULTS_DIR = ROOT / "data" / "derived" / "rheology"
OUT_DIR = ROOT / "figures" / "output" / "rheology"


def _extract_dextran_conc(text: str) -> int | None:
    """
    Extract dextran concentration index from:
      - filenames like 'dextran_2_creep_recovery.csv'
      - sample names like 'Dextran_2_S3_50Pa'
    """
    m = re.search(r"dextran_(\d+)", str(text), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _save(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")


def _set_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (6.2, 3.8),
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 1.0,
            "savefig.transparent": False,
        }
    )


def _add_panel_label(ax: plt.Axes, label: str) -> None:
    """Add a publication-style panel label (A, B, C...) outside the axes."""
    fig = ax.figure
    pos = ax.get_position()
    fig.text(
        pos.x0 - 0.035,
        pos.y1 + 0.025,
        label,
        transform=fig.transFigure,
        ha="left",
        va="bottom",
        fontsize=14,
        fontweight="bold",
        color="black",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
        zorder=10,
    )


def plot1_recovery_components_by_dextran(ax: plt.Axes | None = None) -> plt.Axes:
    """
    Stacked bars: elastic / viscoelastic / plastic fractions (%)
    vs dextran concentration with error bars.
    """
    path = RESULTS_DIR / "Recovery_Components_by_hand.csv"
    if not path.exists():
        print(f"[WARN] Missing file: {path}")
        return ax if ax is not None else plt.gca()

    df = pd.read_csv(path)
    df["dextran"] = df["Sample"].map(_extract_dextran_conc)
    df = df.dropna(subset=["dextran"]).copy()
    df["dextran"] = df["dextran"].astype(int)

    cols = [
        "Elastic fraction (%)",
        "Viscoelastic fraction (%)",
        "Plastic fraction (%)",
    ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")

    g = df.groupby("dextran")[cols].agg(["mean", "std"]).sort_index()

    x = g.index.to_numpy()
    elastic_m = g[(cols[0], "mean")].to_numpy()
    elastic_s = g[(cols[0], "std")].to_numpy()
    visco_m = g[(cols[1], "mean")].to_numpy()
    visco_s = g[(cols[1], "std")].to_numpy()
    plastic_m = g[(cols[2], "mean")].to_numpy()
    plastic_s = g[(cols[2], "std")].to_numpy()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax.bar(x, elastic_m, yerr=elastic_s, capsize=3, label=r"Elastic $\phi_{\rm el}$", color="#4C78A8")
    ax.bar(x, visco_m, bottom=elastic_m, yerr=visco_s, capsize=3, label=r"Viscoelastic $\phi_{\rm ve}$", color="#F58518")
    ax.bar(x, plastic_m, bottom=elastic_m + visco_m, yerr=plastic_s, capsize=3, label=r"Plastic $\phi_{\rm pl}$", color="#54A24B")

    ax.set_title("")
    ax.set_xlabel("Dextran concentration (wt%)")
    ax.set_ylabel("Component Fraction (%)")
    ax.set_ylim(0, 110)
    ax.set_xticks(x)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    if ax is None:
        _save(fig, "fig1_recovery_components_vs_dextran")
        plt.close(fig)

    return ax


def _load_creep_recovery_concat() -> pd.DataFrame:
    paths = sorted(RESULTS_DIR.glob("*_creep_recovery.csv"))
    if not paths:
        raise FileNotFoundError(f"No '*_creep_recovery.csv' found in {RESULTS_DIR}")

    frames: list[pd.DataFrame] = []
    for p in paths:
        dex = _extract_dextran_conc(p.name)
        if dex is None:
            continue
        d = pd.read_csv(p)
        d["dextran"] = dex
        d["source_file"] = p.name
        frames.append(d)

    if not frames:
        raise FileNotFoundError(
            f"Found creep recovery CSVs but none matched Dextran_* naming in {RESULTS_DIR}"
        )
    return pd.concat(frames, ignore_index=True)


def plot2_zener_parameters_double_y(ax: plt.Axes | None = None) -> tuple[plt.Axes, plt.Axes]:
    """
    Double y-axis plot:
      - left axis: G1, G2 (Pa) as side-by-side bars
      - right axis: eta (Pa·s) as a line with markers
    Aggregated as mean ± SD across samples for each dextran concentration.
    """
    df = _load_creep_recovery_concat()
    needed = ["zener_G1 (Pa)", "zener_G2 (Pa)", "zener_η2 (Pa·s)"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in creep_recovery CSV(s): {missing}")

    g = (
        df.groupby("dextran")[needed]
        .agg(["mean", "std"])
        .sort_index()
    )

    x = g.index.to_numpy(dtype=float)
    g1_m = g[("zener_G1 (Pa)", "mean")].to_numpy()
    g1_s = g[("zener_G1 (Pa)", "std")].to_numpy()
    g2_m = g[("zener_G2 (Pa)", "mean")].to_numpy()
    g2_s = g[("zener_G2 (Pa)", "std")].to_numpy()
    eta_m = g[("zener_η2 (Pa·s)", "mean")].to_numpy()
    eta_s = g[("zener_η2 (Pa·s)", "std")].to_numpy()

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    ax2 = ax.twinx()

    width = 0.35
    ax.bar(x - width / 2, g1_m, width=width, yerr=g1_s, capsize=3, label=r"$G_{\rm perm}$", color="#4C78A8")
    ax.bar(x + width / 2, g2_m, width=width, yerr=g2_s, capsize=3, label=r"$G_{\rm trans}$", color="#72B7B2")

    ax2.errorbar(
        x,
        eta_m,
        yerr=eta_s,
        fmt="-o",
        color="#F58518",
        linewidth=1.5,
        markersize=4,
        capsize=3,
        label=r"$\eta_{\rm trans}$",
    )

    ax.set_title("")
    ax.set_xlabel("Dextran concentration (wt%)")
    ax.set_ylabel(r"Shear Modulus $G_{\rm perm}$, $G_{\rm trans}$ (Pa)", color="#4C78A8")
    ax2.set_ylabel(r"Viscosity $\eta_{\rm trans}$ (Pa$\cdot$s)", color="#F58518")
    ax.tick_params(axis="y", labelcolor="#4C78A8")
    ax2.tick_params(axis="y", labelcolor="#F58518")
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, ncols=3, loc="upper center")

    if ax is None:
        _save(fig, "fig2_zener_fit_parameters_vs_dextran")
        plt.close(fig)

    return ax, ax2


def plot3_r2_by_model(ax: plt.Axes | None = None) -> plt.Axes:
    """
    Bar plot: mean ± SD R² for each model (across all samples),
    with individual sample points overlayed.
    """
    df = _load_creep_recovery_concat()

    model_cols = {
        "Zener": "zener_R2 Score",
        "Burgers": "burgers_R2 Score",
        "Maxwell": "maxwell_R2 Score",
    }
    missing = [c for c in model_cols.values() if c not in df.columns]
    if missing:
        raise ValueError(f"Missing R² columns in creep_recovery CSV(s): {missing}")

    # long format
    rows = []
    for model, col in model_cols.items():
        for _, r in df[["dextran", col]].dropna().iterrows():
            rows.append({"model": model, "r2": float(r[col]), "dextran": int(r["dextran"])})
    long = pd.DataFrame(rows)

    order = list(model_cols.keys())  # Zener, Burgers, Maxwell
    stats = long.groupby("model")["r2"].agg(["mean", "std"]).reindex(order)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    x = np.arange(len(order))
    ax.bar(
        x,
        stats["mean"].to_numpy(),
        yerr=stats["std"].to_numpy(),
        capsize=3,
        color="#4C78A8",
        alpha=0.85,
    )

    # overlay points (jittered)
    rng = np.random.default_rng(0)
    for i, model in enumerate(order):
        vals = long.loc[long["model"] == model, "r2"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(
            np.full_like(vals, i, dtype=float) + jitter,
            vals,
            s=18,
            color="black",
            alpha=0.65,
            linewidths=0,
        )

    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel(r"Fitting goodness ($R^2$)")
    ax.set_ylim(0.85, 1.05)
    ax.set_xticks(x, order)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    if ax is None:
        _save(fig, "fig3_r2_by_model")
        plt.close(fig)

    return ax


def plot4_storage_loss_moduli(ax: plt.Axes | None = None) -> tuple[plt.Axes, plt.Axes]:
    """
    Double y-axis plot: storage (G') and loss (G'') moduli vs dextran concentration (absolute values).
    Inset: same data normalised by their respective values at dextran 0% (G/G₀), single axis.
    """
    paths = sorted(RESULTS_DIR.glob("*_amplitude_sweep.csv"))
    if not paths:
        print(f"[WARN] No '*_amplitude_sweep.csv' found in {RESULTS_DIR}")
        return ax if ax is not None else plt.gca()

    frames: list[pd.DataFrame] = []
    for p in paths:
        dex = _extract_dextran_conc(p.name)
        if dex is None:
            continue
        d = pd.read_csv(p)
        d["dextran"] = dex
        frames.append(d)

    if not frames:
        print(f"[WARN] Found amplitude sweep CSV(s) but none matched Dextran_* naming in {RESULTS_DIR}")
        return ax if ax is not None else plt.gca()

    df = pd.concat(frames, ignore_index=True)
    needed = ["Storage Modulus (Pa)", "Loss Modulus (Pa)"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in amplitude sweep CSV(s): {missing}")

    g = df.groupby("dextran")[needed].agg(["mean", "std"]).sort_index()
    x = g.index.to_numpy(dtype=float)

    gp_m = g[("Storage Modulus (Pa)", "mean")].to_numpy()
    gp_s = g[("Storage Modulus (Pa)", "std")].to_numpy()
    gpp_m = g[("Loss Modulus (Pa)", "mean")].to_numpy()
    gpp_s = g[("Loss Modulus (Pa)", "std")].to_numpy()

    # Normalise by the value at dextran = 0 wt%
    ref_idx = np.where(x == 0)[0]
    if len(ref_idx) == 0:
        raise ValueError("No dextran=0 reference found for normalisation of G', G''")
    ref = ref_idx[0]
    gp_ref = gp_m[ref]
    gpp_ref = gpp_m[ref]

    gp_norm = gp_m / gp_ref
    gp_norm_s = gp_s / gp_ref
    gpp_norm = gpp_m / gpp_ref
    gpp_norm_s = gpp_s / gpp_ref

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    # Main plot: absolute values, double y-axis
    ax2 = ax.twinx()

    ax.errorbar(x, gp_m, yerr=gp_s, fmt="-o", color="#4C78A8", linewidth=1.5, markersize=6, capsize=3, label=r"$G'$ (storage)")
    ax2.errorbar(x, gpp_m, yerr=gpp_s, fmt="-s", color="#F58518", linewidth=1.5, markersize=6, capsize=3, label=r"$G''$ (loss)")

    ax.set_title("")
    ax.set_xlabel("Dextran concentration (wt%)")
    ax.set_ylabel(r"Storage modulus $G'$ (Pa)", color="#4C78A8")
    ax2.set_ylabel(r"Loss modulus $G''$ (Pa)", color="#F58518")
    ax.tick_params(axis="y", labelcolor="#4C78A8")
    ax2.tick_params(axis="y", labelcolor="#F58518")
    ax.set_xticks(x)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, ncols=2, loc="upper center", fontsize=8)

    # Inset: normalised moduli (G/G₀) on a single axis
    ax_ins = ax.inset_axes([0.60, 0.10, 0.36, 0.30])
    ax_ins.set_facecolor("white")
    ax_ins.patch.set_alpha(0.92)

    ax_ins.errorbar(x, gp_norm, yerr=gp_norm_s, fmt="-o", color="#4C78A8", linewidth=1.0, markersize=3, capsize=2)
    ax_ins.errorbar(x, gpp_norm, yerr=gpp_norm_s, fmt="-s", color="#F58518", linewidth=1.0, markersize=3, capsize=2)

    ax_ins.set_ylabel(r"$G/G_0$", fontsize=6)
    ax_ins.set_xlabel("Dextran concentration (wt%)", fontsize=6)
    ax_ins.tick_params(axis="both", labelsize=5)
    ax_ins.set_xticks(x)
    ax_ins.grid(axis="y", alpha=0.2, linewidth=0.5)
    for spine in ax_ins.spines.values():
        spine.set_linewidth(0.6)

    if ax is None:
        _save(fig, "fig4_storage_loss_moduli_vs_dextran")
        plt.close(fig)

    return ax, ax2


def plot_all_mosaic() -> None:
    """
    Generate a 2x2 mosaic figure with the 4 data plots.
    Layout:
    Row 1: plot1 (Recovery) | plot3 (R2 Score)
    Row 2: plot4 (Moduli)   | plot2 (Zener Params)
    """
    fig = plt.figure(figsize=(14, 11))
    # Use constrained_layout for better handling of double Y axes
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.45)

    # Row 1: Recovery components (A) | Fitting results (B)
    ax1 = fig.add_subplot(gs[0, 0])
    plot1_recovery_components_by_dextran(ax1)
    _add_panel_label(ax1, "A")

    ax3 = fig.add_subplot(gs[0, 1])
    plot3_r2_by_model(ax3)
    _add_panel_label(ax3, "B")

    # Row 2: Amplitude sweep (C) | Zener parameters (D)
    ax4 = fig.add_subplot(gs[1, 0])
    plot4_storage_loss_moduli(ax4)
    _add_panel_label(ax4, "C")

    ax2 = fig.add_subplot(gs[1, 1])
    plot2_zener_parameters_double_y(ax2)
    _add_panel_label(ax2, "D")

    # Final save with more space between columns to avoid label overlap
    plt.subplots_adjust(wspace=0.4)
    _save(fig, "mosaic_all_plots")
    plt.close(fig)


def plot_figure1_rheology() -> None:
    """Figure 1: 1×2 layout — (A) Recovery components | (B) Storage/loss moduli."""
    fig = plt.figure(figsize=(14, 5.5))
    gs = fig.add_gridspec(1, 2, wspace=0.50)

    ax_a = fig.add_subplot(gs[0, 0])
    plot1_recovery_components_by_dextran(ax_a)
    _add_panel_label(ax_a, "A")

    ax_b = fig.add_subplot(gs[0, 1])
    plot4_storage_loss_moduli(ax_b)
    _add_panel_label(ax_b, "B")

    _save(fig, "figure1_main")
    plt.close(fig)


def plot_figure2_rheology() -> None:
    """Figure 2: 1×2 layout — (A) Fitting goodness (R²) | (B) Zener parameters."""
    fig = plt.figure(figsize=(14, 5.5))
    gs = fig.add_gridspec(1, 2, wspace=0.50)

    ax_a = fig.add_subplot(gs[0, 0])
    plot3_r2_by_model(ax_a)
    _add_panel_label(ax_a, "A")

    ax_b = fig.add_subplot(gs[0, 1])
    plot2_zener_parameters_double_y(ax_b)
    _add_panel_label(ax_b, "B")

    _save(fig, "figure2_main")
    plt.close(fig)


def main() -> None:
    _set_pub_style()

    if not RESULTS_DIR.exists():
        raise FileNotFoundError(
            f"Cannot build Figures 1 and 2 because derived rheology tables are missing:\n"
            f"  - {RESULTS_DIR}\n"
            "These CSVs are shipped under data/derived/rheology/ in this repository."
        )

    # Gentle warning if Dextran=3 is expected but missing in Batch2.
    have_creep = sorted(RESULTS_DIR.glob("*_creep_recovery.csv"))
    have_amp = sorted(RESULTS_DIR.glob("*_amplitude_sweep.csv"))
    dex_creep = sorted({d for d in (_extract_dextran_conc(p.name) for p in have_creep) if d is not None})
    dex_amp = sorted({d for d in (_extract_dextran_conc(p.name) for p in have_amp) if d is not None})
    dex_hand = []
    hand_path = RESULTS_DIR / "Recovery_Components_by_hand.csv"
    if hand_path.exists():
        tmp = pd.read_csv(hand_path)
        dex_hand = sorted({d for d in tmp["Sample"].map(_extract_dextran_conc).dropna().astype(int).unique()})

    expected = [0, 1, 2, 3]
    if dex_creep and dex_creep != expected:
        print(f"[INFO] Dextran concentrations found in creep-recovery CSVs: {dex_creep}")
    if dex_amp and dex_amp != expected:
        print(f"[INFO] Dextran concentrations found in amplitude sweep CSVs: {dex_amp}")
    if dex_hand and dex_hand != expected:
        print(f"[INFO] Dextran concentrations found in Recovery_Components_by_hand.csv: {dex_hand}")

    plot1_recovery_components_by_dextran()
    plot2_zener_parameters_double_y()
    plot3_r2_by_model()
    plot4_storage_loss_moduli()
    plot_all_mosaic()
    plot_figure1_rheology()
    plot_figure2_rheology()

    print(f"[OK] Wrote figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()


