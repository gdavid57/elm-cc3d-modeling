#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Generate Supplementary Figure S2 (strain regime of the creep experiments).

Panels
  A  Shear stress vs shear strain (first loading ramp of every sample), with the
     mean initial slope of each dextran concentration and the 50 Pa creep stress.
  B  Creep strain vs time at 50 Pa (individual samples and mean), with the LVR
     limit of each concentration and the first seconds excluded from the fits.
  C  Storage modulus G' vs strain amplitude (mean +/- SD of the amplitude sweeps),
     LVR limits (open circles), range of strains reached during the 50 Pa creep
     (grey band) and G_perm + G_trans of the Zener fits over that range (bars).

Inputs
  data/derived/rheology/curves/dextran_*_{stress_strain,creep_50Pa,amplitude_sweep}_curves.csv
      compact curve extracts, written by analysis/extract_rheology_curves.py
      from the raw Anton Paar exports (data/raw/rheology/, FigShare)
  data/derived/rheology/dextran_*_creep_recovery.csv   (Zener fits, Figure 2)

Outputs
  figures/output/rheology/FigureS2.png and FigureS2.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "figures"))
sys.path.insert(0, str(ROOT / "analysis"))

# Shared style and helpers of the other rheology figures (Figures 1 and 2).
from generate_rheology_plots import (  # noqa: E402
    OUT_DIR,
    RESULTS_DIR,
    _add_panel_label,
    _save,
    _set_pub_style,
)
from calculate_lver_moduli import analyze_lver  # noqa: E402  (same LVR criterion as Figure 1)

CURVES_DIR = RESULTS_DIR / "curves"
DEXTRAN_LEVELS = [0, 1, 2]
# Dextran colour code shared by the microscopy and simulation figures.
_VIRIDIS = plt.get_cmap("viridis")
DEXTRAN_PALETTE = {0: _VIRIDIS(0.15), 1: _VIRIDIS(0.5), 2: _VIRIDIS(0.85)}
GREY = "0.35"

CREEP_STRESS = 50.0       # Pa
T_PRUNE_START = 1.84      # s, creep points before this are excluded from the fits
                          # (same value as analysis/calculate_rheological_fitting.py)
SLOPE_MAX_STRAIN = 0.0035  # strain window of the initial slope of the stress-strain curves
SLOW_RAMP_RATE = 0.005     # 1/s; the 0 wt% ramps were run more slowly than the others


def _read_curves(kind: str, dex: int) -> pd.DataFrame:
    path = CURVES_DIR / f"dextran_{dex}_{kind}_curves.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}.\nRegenerate it with: python analysis/extract_rheology_curves.py "
            "(needs the raw rheology CSVs in data/raw/rheology/, see data/raw/README.md)."
        )
    return pd.read_csv(path)


def _initial_slope(strain: np.ndarray, stress: np.ndarray) -> tuple[float, float, float]:
    """Slope of the stress-strain curve through its first point, for strain <= 0.35 %."""
    g0, s0 = strain[0], stress[0]
    m = (strain > g0 + 1e-7) & (strain <= SLOPE_MAX_STRAIN)
    slope = np.sum((strain[m] - g0) * (stress[m] - s0)) / np.sum((strain[m] - g0) ** 2)
    return slope, g0, s0


def _label(dex: int) -> str:
    return f"{dex} wt%"


# --------------------------------------------------------------------------- A
def plot_stress_strain(ax: plt.Axes) -> dict:
    slopes: dict[int, list[float]] = {}
    dev50: dict[int, list[float]] = {}
    for dex in DEXTRAN_LEVELS:
        df = _read_curves("stress_strain", dex)
        slopes[dex], dev50[dex] = [], []
        for _, d in df.groupby("Sample", sort=True):
            g = d["Shear Strain (1)"].to_numpy()
            s = d["Shear Stress (Pa)"].to_numpy()
            slow = np.nanmedian(d["Shear Rate (1/s)"].to_numpy()[1:]) < SLOW_RAMP_RATE
            ax.plot(g * 100, s, color=DEXTRAN_PALETTE[dex], lw=1.2, alpha=0.8, ls=":" if slow else "-")
            g0_slope, g0, s0 = _initial_slope(g, s)
            slopes[dex].append(g0_slope)
            g50 = np.interp(CREEP_STRESS, s, g)
            dev50[dex].append(100 * (1 - (CREEP_STRESS - s0) / (g0_slope * (g50 - g0))))
        xx = np.array([0.0, 1.0e-2])
        ax.plot(xx * 100, np.mean(slopes[dex]) * xx, color=DEXTRAN_PALETTE[dex], lw=1.5, ls="--")

    ax.axhline(CREEP_STRESS, color=GREY, lw=1.0, ls="-.")
    ax.text(0.03, CREEP_STRESS + 2, "50 Pa (creep stress)", ha="left", va="bottom", fontsize=10, color=GREY)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 115)
    ax.set_xlabel("Shear strain (%)")
    ax.set_ylabel("Shear stress (Pa)")
    for dex in DEXTRAN_LEVELS:
        ax.plot([], [], color=DEXTRAN_PALETTE[dex], lw=1.5, label=_label(dex))
    ax.plot([], [], color="k", lw=1.2, ls="--", label="initial slope")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    return {
        "initial_slope_kPa": {d: (np.mean(v) / 1e3, np.std(v, ddof=1) / 1e3) for d, v in slopes.items()},
        "deviation_at_50Pa_pct": {d: (np.mean(v), np.std(v, ddof=1)) for d, v in dev50.items()},
    }


# --------------------------------------------------------------------------- LVR
def _lvr_table(dex: int) -> pd.DataFrame:
    """LVR limit per amplitude sweep (strain in %), same criterion as analysis/calculate_lver_moduli.py."""
    rows = []
    for sample, d in _read_curves("amplitude_sweep", dex).groupby("Sample", sort=True):
        d = d.rename(columns={
            "Shear Strain (1)": "Shear Strain",
            "Storage Modulus (Pa)": "Storage Modulus",
            "Loss Modulus (Pa)": "Loss Modulus",
        })
        r = analyze_lver(d)
        rows.append({
            "Sample": sample,
            "strain_pct": r["Shear Strain (1)"] * 100,
            "Gp": r["Storage Modulus (Pa)"],
            "stress": np.interp(r["Shear Strain (1)"], d["Shear Strain"], d["Shear Stress (Pa)"]),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B
def plot_creep_strain(ax: plt.Axes, lvr: dict[int, pd.DataFrame]) -> dict:
    ranges: dict[int, tuple[float, float]] = {}
    ax.axvspan(0.3, T_PRUNE_START, color="0.85", lw=0, zorder=0)
    ax.text(0.75, 1.27, "excluded from fits", rotation=90, ha="center", va="top", fontsize=10, color=GREY)
    for dex in DEXTRAN_LEVELS:
        df = _read_curves("creep_50Pa", dex)
        grids, early, end = [], [], []
        for _, d in df.groupby("Sample", sort=True):
            t = d["Time (s)"].to_numpy()
            g = d["Shear Strain (1)"].to_numpy() * 100
            s = d["Shear Stress (Pa)"].to_numpy()
            below = np.where(s < 1.0)[0]  # release, same criterion as calculate_rheological_fitting.py
            i_rel = below[0] if below.size else len(t)
            t_rel = t[i_rel] if below.size else t[-1]
            load = (t >= 0.3) & (t < t_rel)
            ax.plot(t[load], g[load], color=DEXTRAN_PALETTE[dex], lw=0.8, alpha=0.45)
            tg = np.logspace(np.log10(0.3), np.log10(t[i_rel - 1]), 200)
            grids.append(np.interp(tg, t[:i_rel], g[:i_rel]))
            early.append(np.mean(g[(t >= 0.5) & (t <= 3)]))
            end.append(g[i_rel - 1])
        ax.plot(tg, np.mean(grids, axis=0), color=DEXTRAN_PALETTE[dex], lw=2.0)
        ax.axhline(lvr[dex]["strain_pct"].mean(), color=DEXTRAN_PALETTE[dex], lw=1.3, ls="--")
        ranges[dex] = (float(np.mean(early)), float(np.mean(end)))

    ax.set_xscale("log")
    ax.set_xlim(0.3, 320)
    ax.set_ylim(0, 1.3)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Shear strain (%)")
    for dex in DEXTRAN_LEVELS:
        ax.plot([], [], color=DEXTRAN_PALETTE[dex], lw=2.0, label=_label(dex))
    ax.plot([], [], color="k", lw=2.0, label="creep, 50 Pa")
    ax.plot([], [], color="k", lw=1.3, ls="--", label="LVR limit")
    ax.legend(frameon=False, loc="upper right", ncols=2, fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    return {"creep_strain_range_pct": ranges}


# --------------------------------------------------------------------------- C
def _zener_sum(dex: int) -> tuple[float, float]:
    d = pd.read_csv(RESULTS_DIR / f"dextran_{dex}_creep_recovery.csv")
    s = (d["zener_G1 (Pa)"] + d["zener_G2 (Pa)"]).to_numpy()
    return float(s.mean()), float(s.std(ddof=1))


def plot_storage_modulus(ax: plt.Axes, lvr: dict[int, pd.DataFrame], ranges: dict[int, tuple[float, float]]) -> dict:
    grid = np.logspace(-2, np.log10(3), 60)  # strain amplitude, %
    ax.axvspan(0.42, 0.86, color="0.88", lw=0, zorder=0)
    stats: dict[str, dict] = {"G_prime_over_creep_range_kPa": {}, "zener_sum_kPa": {}}
    for dex in DEXTRAN_LEVELS:
        curves, per_sample = [], []
        for _, d in _read_curves("amplitude_sweep", dex).groupby("Sample", sort=True):
            x = d["Shear Strain (1)"].to_numpy() * 100
            y = d["Storage Modulus (Pa)"].to_numpy()
            curves.append(np.exp(np.interp(np.log(grid), np.log(x), np.log(y))))
            per_sample.append((x, y))
        c = np.array(curves)
        m, sd = c.mean(0), c.std(0, ddof=1)
        col = DEXTRAN_PALETTE[dex]
        ax.plot(grid, m / 1e3, color=col, lw=2.0)
        ax.fill_between(grid, (m - sd) / 1e3, (m + sd) / 1e3, color=col, alpha=0.2, lw=0)
        ax.plot([lvr[dex]["strain_pct"].mean()], [lvr[dex]["Gp"].mean() / 1e3], "o", ms=7, mfc="white",
                mec=col, mew=1.8, zorder=5)
        e, n = ranges[dex]
        zm, zs = _zener_sum(dex)
        ax.plot([e, n], [zm / 1e3] * 2, color=col, lw=3.5, solid_capstyle="butt", zorder=4)
        ax.fill_between([e, n], (zm - zs) / 1e3, (zm + zs) / 1e3, color=col, alpha=0.25, lw=0, zorder=3)
        g_at = lambda s: np.mean([np.exp(np.interp(np.log(s), np.log(x), np.log(y))) for x, y in per_sample])
        stats["G_prime_over_creep_range_kPa"][dex] = (g_at(e) / 1e3, g_at(n) / 1e3)
        stats["zener_sum_kPa"][dex] = (zm / 1e3, zs / 1e3)

    ax.set_xscale("log")
    ax.set_xlim(0.01, 3)
    ax.set_ylim(6, 16.5)
    ax.set_xlabel("Shear strain amplitude (%)")
    ax.set_ylabel(r"Storage modulus $G'$ (kPa)")
    ax.plot([], [], "o", ms=7, mfc="white", mec="k", mew=1.8, ls="", label="LVR limit")
    ax.plot([], [], color="k", lw=3.5, label=r"$G_{\rm perm}+G_{\rm trans}$")
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, fc="0.88", label="creep strains"))
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    return stats


def plot_figure_s2() -> None:
    """Figure S2: 1x3 layout - (A) stress-strain | (B) creep strain vs time | (C) G' vs strain amplitude."""
    lvr = {dex: _lvr_table(dex) for dex in DEXTRAN_LEVELS}

    fig = plt.figure(figsize=(19, 5.5))
    gs = fig.add_gridspec(1, 3, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, 0])
    stats = plot_stress_strain(ax_a)
    _add_panel_label(ax_a, "A")

    ax_b = fig.add_subplot(gs[0, 1])
    stats.update(plot_creep_strain(ax_b, lvr))
    _add_panel_label(ax_b, "B")

    ax_c = fig.add_subplot(gs[0, 2])
    stats.update(plot_storage_modulus(ax_c, lvr, stats["creep_strain_range_pct"]))
    _add_panel_label(ax_c, "C")

    _save(fig, "FigureS2")
    plt.close(fig)

    stats["LVR_strain_pct"] = {d: (t["strain_pct"].mean(), t["strain_pct"].std(ddof=1)) for d, t in lvr.items()}
    stats["LVR_stress_Pa"] = {d: (t["stress"].mean(), t["stress"].std(ddof=1)) for d, t in lvr.items()}
    stats["G_prime_at_LVR_kPa"] = {d: (t["Gp"].mean() / 1e3, t["Gp"].std(ddof=1) / 1e3) for d, t in lvr.items()}
    print("Figure S2 summary (mean, SD with n-1):")
    for key, val in stats.items():
        print(f"  {key}: " + "; ".join(f"{d} wt%: {v[0]:.3g} +/- {v[1]:.2g}" if key not in (
            "creep_strain_range_pct", "G_prime_over_creep_range_kPa") else f"{d} wt%: {v[0]:.3g} -> {v[1]:.3g}"
            for d, v in val.items()))


def main() -> None:
    _set_pub_style()
    plot_figure_s2()
    print(f"[OK] Wrote Figure S2 to: {OUT_DIR}")


if __name__ == "__main__":
    main()
