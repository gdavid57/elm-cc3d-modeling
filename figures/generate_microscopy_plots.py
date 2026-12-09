# SPDX-License-Identifier: GPL-3.0-or-later
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.patches import Ellipse
import seaborn as sns
from pathlib import Path
import argparse
import sys
import tifffile
import re

# --- Configuration ---
def set_microscopy_style():
    plt.rcParams.update({
        "figure.figsize": (12, 14),
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "legend.title_fontsize": 13,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "savefig.dpi": 600,
    })

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "raw" / "microscopy" / "images"
RES_DIR = ROOT / "data" / "derived" / "microscopy"
OUT_DIR = ROOT / "figures" / "output" / "microscopy"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIGSHARE_HINT = (
    "Unpack the FigShare confocal stacks into data/raw/microscopy/images/ "
    "(DOI to come). See data/raw/README.md."
)
DEXTRAN_LEVELS = [0, 1, 2]
_VIRIDIS = plt.get_cmap("viridis")
DEXTRAN_PALETTE = {
    0: _VIRIDIS(0.15),
    1: _VIRIDIS(0.5),
    2: _VIRIDIS(0.85),
}

def add_panel_label(ax, label):
    """Add a publication-style panel label (A, B, C...) to the top-left of an axes."""
    ax.text(
        -0.1,
        1.1,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="black",
        zorder=10,
    )

def format_dextran_legend(ax, **kwargs):
    """Format dextran legends as title 'Dextran' with entries in wt%."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    formatted = []
    for label in labels:
        try:
            value = float(label)
            if value.is_integer():
                formatted.append(f"{int(value)} wt%")
            else:
                formatted.append(f"{value:g} wt%")
        except ValueError:
            formatted.append(label)
    ax.legend(handles, formatted, title="Dextran", **kwargs)

def step_to_min(step):
    return (step + 1) * 30

def plot_microscopy_mosaic(start_label='A'):
    set_microscopy_style()
    offset = ord(start_label) - ord('A')
    fig = plt.figure()
    # 4 rows grid for better control over alignment
    gs = fig.add_gridspec(4, 4, hspace=0.5, wspace=0.5)

    # --- ROW 0: Representative Images & Brightness ---
    representative_samples = {0: "sample_1", 1: "sample_3", 2: "sample_7"}
    for i, dex in enumerate([0, 1, 2]):
        ax = fig.add_subplot(gs[0, i])
        s_name = representative_samples[dex]
        img_path = IMG_DIR / f"dextran_{dex}" / s_name / f"{s_name}_t11_convolved.tiff"
        
        if img_path.exists():
            data = tifffile.imread(img_path)
            mip = np.max(data, axis=0)
            # Use 99.9th percentile for robust normalization
            vmax = np.percentile(mip, 99.9)
            ax.imshow(mip, cmap='magma', vmax=vmax)
        else:
            ax.text(0.5, 0.5, f"Image not found\n{s_name}", ha='center', va='center')
            
        ax.set_title(f"{dex} wt% dextran", pad=10)
        ax.axis('off')
        add_panel_label(ax, chr(ord('A') + offset + i))

    # Panel D: Brightness (CNR) trend: first vs last time step
    ax_snr = fig.add_subplot(gs[0, 3])
    df_snr = pd.read_csv(RES_DIR / "brightness_analysis" / "brightness_metrics.csv")
    
    # Filter for first and last time steps
    t_min, t_max = df_snr['Time step'].min(), df_snr['Time step'].max()
    df_snr_trend = df_snr[df_snr['Time step'].isin([t_min, t_max])].copy()
    df_snr_trend['Time'] = df_snr_trend['Time step'].apply(lambda x: "30 min" if x == t_min else "360 min")
    
    sns.barplot(data=df_snr_trend, x='Dextran concentration', y='CNR', hue='Time', ax=ax_snr, palette='muted', capsize=.1, errorbar='sd')
    ax_snr.set_title("")
    ax_snr.set_xlabel("Dextran concentration (wt%)")
    ax_snr.set_ylabel("Contrast-to-noise ratio")
    ax_snr.legend(title=None, fontsize=8)
    add_panel_label(ax_snr, chr(ord('D') + offset))

    # --- Data Export for documentation ---
    with open(OUT_DIR / "quantitative_summary.txt", "w") as f:
        f.write("=== MICROSCOPY QUANTITATIVE SUMMARY ===\n\n")
        
        f.write(f"--- Panel {chr(ord('D') + offset)}: CNR Trend ---\n")
        snr_summary = df_snr_trend.groupby(['Dextran concentration', 'Time'])['CNR'].agg(['mean', 'std']).reset_index()
        f.write(snr_summary.to_string(index=False) + "\n\n")

    # Load Group Metrics
    df_group = pd.read_csv(RES_DIR / "group_analysis" / "group_metrics.csv")
    df_group['Time (min)'] = df_group['Time step'].apply(step_to_min)

    with open(OUT_DIR / "quantitative_summary.txt", "a") as f:
        f.write(f"--- Panel {chr(ord('F') + offset)} & {chr(ord('G') + offset)}: Morphology Evolution (Solidity & Volume) ---\n")
        morph_summary = df_group.groupby(['Dextran concentration', 'Time (min)'])[['Solidity', 'Volume']].agg(['mean', 'std']).reset_index()
        f.write(morph_summary.to_string() + "\n\n")

    # --- ROW 1 & 2: Morphology (E at left of F and G) ---
    
    # Panel E: Solidity vs Volume (Grand Scatter Plot - spans row 1 and 2)
    # Only for the last time step (360 min)
    ax_scatter = fig.add_subplot(gs[1:3, 0:2])
    df_last = df_group[df_group['Time step'] == 11].copy()
    sns.scatterplot(
        data=df_last,
        x='Volume',
        y='Solidity',
        hue='Dextran concentration',
        hue_order=DEXTRAN_LEVELS,
        ax=ax_scatter,
        palette=DEXTRAN_PALETTE,
        alpha=0.6,
    )
    ax_scatter.set_title("")
    ax_scatter.set_xlabel(r"Bright volume ($\mu m^3$)")
    ax_scatter.set_ylabel("Solidity")
    format_dextran_legend(ax_scatter)
    add_panel_label(ax_scatter, chr(ord('E') + offset))

    # Panel F: Solidity vs Time (Top Right)
    ax_sol_t = fig.add_subplot(gs[1, 2:4])
    sns.lineplot(
        data=df_group,
        x='Time (min)',
        y='Solidity',
        hue='Dextran concentration',
        hue_order=DEXTRAN_LEVELS,
        ax=ax_sol_t,
        palette=DEXTRAN_PALETTE,
        errorbar='sd',
        marker='o',
    )
    ax_sol_t.set_title("")
    ax_sol_t.set_xlabel("Time (min)")
    ax_sol_t.set_ylabel("Solidity")
    format_dextran_legend(ax_sol_t, loc='lower left')
    add_panel_label(ax_sol_t, chr(ord('F') + offset))

    # Panel G: Volume vs Time (Bottom Right - aligned vertically with F and horizontally with E)
    ax_vol_t = fig.add_subplot(gs[2, 2:4])
    sns.lineplot(
        data=df_group,
        x='Time (min)',
        y='Volume',
        hue='Dextran concentration',
        hue_order=DEXTRAN_LEVELS,
        ax=ax_vol_t,
        palette=DEXTRAN_PALETTE,
        errorbar='sd',
    )
    ax_vol_t.set_title("")
    ax_vol_t.set_xlabel("Time (min)")
    ax_vol_t.set_ylabel(r"Bright volume ($\mu m^3$)")
    format_dextran_legend(ax_vol_t, fontsize=8)
    add_panel_label(ax_vol_t, chr(ord('G') + offset))

    # --- ROW 3: Population, Spacing & Aspect Ratio ---
    
    # Panel H: Inter-bacterial Spacing (Left)
    ax_dist = fig.add_subplot(gs[3, 0])
    df_dist = pd.read_csv(RES_DIR / "group_analysis" / "group_distance_distributions.csv")
    df_dist_last = df_dist[df_dist['Time step'] == 11].copy().reset_index(drop=True)
    df_dist_last['_distribution_id'] = np.arange(len(df_dist_last))
    
    dist_cols = [c for c in df_dist_last.columns if c.startswith('Distance_')]
    distance_centers = np.array([float(re.search(r'Distance_([\d\.]+)', c).group(1)) for c in dist_cols])
    bin_width = float(np.diff(distance_centers).mean()) if len(distance_centers) > 1 else 1.0
    df_melted = df_dist_last.melt(
        id_vars=['Dextran concentration', '_distribution_id'],
        value_vars=dist_cols,
        var_name='Distance_Str',
        value_name='Count',
    )
    df_melted['Distance (um)'] = df_melted['Distance_Str'].apply(lambda x: float(re.search(r'Distance_([\d\.]+)', x).group(1)))
    totals = df_melted.groupby('_distribution_id')['Count'].transform('sum')
    df_melted['Density'] = np.where(totals > 0, df_melted['Count'] / (totals * bin_width), 0.0)
    df_agg = df_melted.groupby(['Dextran concentration', 'Distance (um)'])['Density'].mean().reset_index()

    sns.lineplot(
        data=df_melted,
        x='Distance (um)',
        y='Density',
        hue='Dextran concentration',
        hue_order=DEXTRAN_LEVELS,
        ax=ax_dist,
        palette=DEXTRAN_PALETTE,
        errorbar='sd',
    )
    ax_dist.set_title("")
    ax_dist.set_xlabel(r"Voxel-voxel distance ($\mu m$)")
    ax_dist.set_ylabel("Density")
    format_dextran_legend(ax_dist, fontsize=8)
    add_panel_label(ax_dist, chr(ord('H') + offset))

    # Panel I: Population Growth (Middle)
    ax_cells = fig.add_subplot(gs[3, 1:3])
    
    # Calculate global mean bacterial volume per dextran
    df_cells_raw = pd.read_csv(RES_DIR / "cell_analysis" / "cell_metrics.csv")
    bact_vol_map = df_cells_raw.groupby('Dextran concentration')['Volume'].mean().to_dict()
    
    # Estimate cell count for each group
    df_group['Estimated Cell Count'] = df_group.apply(
        lambda row: row['Volume'] / bact_vol_map[row['Dextran concentration']], axis=1
    )
    
    sns.lineplot(
        data=df_group,
        x='Time (min)',
        y='Estimated Cell Count',
        hue='Dextran concentration',
        hue_order=DEXTRAN_LEVELS,
        ax=ax_cells,
        palette=DEXTRAN_PALETTE,
        errorbar='sd',
        marker='s',
    )
    ax_cells.set_title("")
    ax_cells.set_xlabel("Time (min)")
    ax_cells.set_ylabel("Number of cells per colony")
    format_dextran_legend(ax_cells, fontsize=8)
    add_panel_label(ax_cells, chr(ord('I') + offset))

    # Panel J: Aspect Ratio Distribution (Right)
    ax_aspect = fig.add_subplot(gs[3, 3])
    df_aspect = pd.read_csv(RES_DIR / "cell_analysis" / "cell_metrics.csv")
    # Filter out NaN aspect ratios (where it wasn't calculated)
    df_aspect = df_aspect.dropna(subset=['Aspect Ratio'])
    
    # Plot distribution for all time steps analyzed.
    # Use matplotlib boxplot here to avoid seaborn version-specific palette/legend bugs.
    grouped_aspect = []
    labels = []
    for dex in DEXTRAN_LEVELS:
        vals = (
            df_aspect.loc[df_aspect['Dextran concentration'] == dex, 'Aspect Ratio']
            .dropna()
            .to_numpy()
        )
        grouped_aspect.append(vals)
        labels.append(str(dex))

    bp = ax_aspect.boxplot(
        grouped_aspect,
        labels=labels,
        patch_artist=True,
        showfliers=False,
    )
    for i, patch in enumerate(bp['boxes']):
        dex = DEXTRAN_LEVELS[i]
        patch.set_facecolor(DEXTRAN_PALETTE[dex])
        patch.set_alpha(0.9)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(1.2)
    ax_aspect.set_title("")
    ax_aspect.set_xlabel("Dextran concentration (wt%)")
    ax_aspect.set_ylabel("Estimated cell aspect ratio")
    add_panel_label(ax_aspect, chr(ord('J') + offset))

    # Update summary
    with open(OUT_DIR / "quantitative_summary.txt", "a") as f:
        f.write(f"--- Panel {chr(ord('H') + offset)}: Inter-bacterial Spacing (360 min) ---\n")
        f.write(df_agg.groupby('Dextran concentration')['Density'].describe().to_string() + "\n\n")
        
        f.write(f"--- Panel {chr(ord('I') + offset)}: Estimated Cell Count ---\n")
        cell_count_summary = df_group.groupby(['Dextran concentration', 'Time (min)'])['Estimated Cell Count'].agg(['mean', 'std']).reset_index()
        f.write(cell_count_summary.to_string() + "\n\n")
        
        f.write(f"--- Panel {chr(ord('J') + offset)}: Aspect Ratio Summary ---\n")
        aspect_summary = df_aspect.groupby('Dextran concentration')['Aspect Ratio'].agg(['mean', 'std', 'median']).reset_index()
        f.write(aspect_summary.to_string() + "\n\n")

    # Final save
    plt.savefig(OUT_DIR / "microscopy_mosaic.pdf", bbox_inches='tight')
    plt.savefig(OUT_DIR / "microscopy_mosaic.png", bbox_inches='tight')
    plt.close()
    print(f"\n[OK] Updated microscopy mosaic saved to: {OUT_DIR}")
    print(f"[OK] Quantitative summary saved to: {OUT_DIR / 'quantitative_summary.txt'}")

def _draw_confidence_ellipse(x, y, ax, n_std = 1.5, **kwargs):
    """Draw an n_std-sigma confidence ellipse for bivariate data (x, y).

    The ellipse is aligned with the principal axes of the empirical covariance
    matrix, making it suitable for highlighting the spread of each condition.
    """
    if len(x) < 3:
        return None
    cov = np.cov(x, y)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    width  = 2.0 * n_std * np.sqrt(np.maximum(eigenvalues[0], 0.0))
    height = 2.0 * n_std * np.sqrt(np.maximum(eigenvalues[1], 0.0))
    ellipse = Ellipse(
        xy=(float(np.mean(x)), float(np.mean(y))),
        width=width, height=height, angle=angle,
        **kwargs,
    )
    ax.add_patch(ellipse)
    return ellipse


# Pixel size of the processed confocal stacks shown in Figure 3B-D.
# Same value as analysis/calculate_cell_metrics.RESOLUTIONS (X/Y = 0.11 µm).
# The TIFF tags do not store a usable resolution (XResolution = (1, 1), unit NONE).
MICROSCOPY_XY_UM_PER_PIXEL = 0.11


def add_image_scalebar(ax, length_um: float = 20.0, um_per_pixel: float = MICROSCOPY_XY_UM_PER_PIXEL,
                       color: str = "white") -> None:
    """Draw a scale bar with its length label in the lower-right corner of an image axes.

    Coordinates are image pixels (imshow default extent). Style follows the Figure 7
    scale bars (_draw_shared_scalebar): a plain horizontal line with the length above it.
    """
    img = ax.images[0]
    nrows, ncols = img.get_array().shape[:2]
    length_px = float(length_um) / float(um_per_pixel)
    margin_x = 0.05 * ncols
    margin_y = 0.05 * nrows
    x1 = ncols - 0.5 - margin_x
    x0 = x1 - length_px
    y = nrows - 0.5 - margin_y
    ax.plot([x0, x1], [y, y], color=color, linewidth=3.0, solid_capstyle="butt", zorder=5)
    label = f"{int(length_um)} µm" if float(length_um).is_integer() else f"{length_um:g} µm"
    ax.text(0.5 * (x0 + x1), y - 0.015 * nrows, label, color=color, ha="center", va="bottom",
            fontsize=12, zorder=5)


def build_figure3_DABC() -> None:
    """New Figure 3: 2 rows × 2 cols — (A) CNR, (B) 0% image, (C) 1% image, (D) 2% image."""
    set_microscopy_style()
    representative_samples = {0: "sample_1", 1: "sample_3", 2: "sample_7"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel A: CNR barplot (top-left)
    df_snr = pd.read_csv(RES_DIR / "brightness_analysis" / "brightness_metrics.csv")
    t_min, t_max = df_snr['Time step'].min(), df_snr['Time step'].max()
    df_snr_trend = df_snr[df_snr['Time step'].isin([t_min, t_max])].copy()
    df_snr_trend['Time'] = df_snr_trend['Time step'].apply(
        lambda x: "30 min" if x == t_min else "360 min"
    )
    sns.barplot(
        data=df_snr_trend, x='Dextran concentration', y='CNR', hue='Time',
        ax=ax_a, palette='muted', capsize=.1, errorbar='sd',
    )
    ax_a.set_title("")
    ax_a.set_xlabel("Dextran concentration (wt%)")
    ax_a.set_ylabel("Contrast-to-noise ratio")
    ax_a.legend(title=None)
    add_panel_label(ax_a, "A")

    # Panels B, C, D: representative images (top-right, bottom-left, bottom-right)
    image_axes   = [ax_b, ax_c, ax_d]
    panel_letters = ['B', 'C', 'D']
    for i, dex in enumerate([0, 1, 2]):
        ax = image_axes[i]
        s_name = representative_samples[dex]
        img_path = IMG_DIR / f"dextran_{dex}" / s_name / f"{s_name}_t11_convolved.tiff"
        if img_path.exists():
            data = tifffile.imread(img_path)
            mip = np.max(data, axis=0)
            vmax = np.percentile(mip, 99.9)
            ax.imshow(mip, cmap='magma', vmax=vmax)
            add_image_scalebar(ax, length_um=20.0)
        else:
            ax.text(0.5, 0.5, f"Image not found\n{s_name}", ha='center', va='center')
        ax.set_title(f"{dex} wt% dextran", pad=10)
        ax.axis('off')
        add_panel_label(ax, panel_letters[i])

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure3_main.pdf", bbox_inches='tight')
    plt.savefig(OUT_DIR / "figure3_main.png", dpi=600, bbox_inches='tight')
    plt.close()
    print(f"[OK] Figure 3 saved to: {OUT_DIR}")


def build_figure4_IJ() -> None:
    """New Figure 4: 1 row × 3 cols — (A) Cell volume evolution, (B) Population growth, (C) Aspect ratio."""
    set_microscopy_style()

    df_group = pd.read_csv(RES_DIR / "group_analysis" / "group_metrics.csv")
    df_group['Time (min)'] = df_group['Time step'].apply(step_to_min)
    df_cells_raw = pd.read_csv(RES_DIR / "cell_analysis" / "cell_metrics.csv")
    df_cells_raw['Time (min)'] = df_cells_raw['Time step'].apply(step_to_min)

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(13, 6.5))

    # Panel A: mean cell volume vs time
    sns.lineplot(
        data=df_cells_raw, x='Time (min)', y='Volume',
        hue='Dextran concentration', hue_order=DEXTRAN_LEVELS,
        ax=ax_a, palette=DEXTRAN_PALETTE, errorbar='sd', marker='o',
    )
    ax_a.set_title("")
    ax_a.set_xlabel("Time (min)")
    ax_a.set_ylabel(r"Apparent cell volume ($\mu m^3$)")
    format_dextran_legend(ax_a)
    add_panel_label(ax_a, "A")

    # Panel B: estimated population growth
    bact_vol_map = df_cells_raw.groupby('Dextran concentration')['Volume'].mean().to_dict()
    df_group['Estimated Cell Count'] = df_group.apply(
        lambda row: row['Volume'] / bact_vol_map[row['Dextran concentration']], axis=1
    )
    sns.lineplot(
        data=df_group, x='Time (min)', y='Estimated Cell Count',
        hue='Dextran concentration', hue_order=DEXTRAN_LEVELS,
        ax=ax_b, palette=DEXTRAN_PALETTE, errorbar='sd', marker='s',
    )
    ax_b.set_title("")
    ax_b.set_xlabel("Time (min)")
    ax_b.set_ylabel("Number of cells per colony")
    format_dextran_legend(ax_b)
    add_panel_label(ax_b, "B")

    # Panel C: cell aspect ratio
    df_aspect = df_cells_raw.dropna(subset=['Aspect Ratio'])
    grouped_aspect = []
    labels_bp = []
    for dex in DEXTRAN_LEVELS:
        vals = (
            df_aspect.loc[df_aspect['Dextran concentration'] == dex, 'Aspect Ratio']
            .dropna()
            .to_numpy()
        )
        grouped_aspect.append(vals)
        labels_bp.append(str(dex))
    bp = ax_c.boxplot(grouped_aspect, labels=labels_bp, patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp['boxes']):
        dex = DEXTRAN_LEVELS[i]
        patch.set_facecolor(DEXTRAN_PALETTE[dex])
        patch.set_alpha(0.9)
    for median in bp['medians']:
        median.set_color('black')
        median.set_linewidth(1.2)
    ax_c.set_title("")
    ax_c.set_xlabel("Dextran concentration (wt%)")
    ax_c.set_ylabel("Estimated cell aspect ratio")
    add_panel_label(ax_c, "C")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure4_main.pdf", bbox_inches='tight')
    plt.savefig(OUT_DIR / "figure4_main.png", dpi=600, bbox_inches='tight')
    plt.close()
    print(f"[OK] Figure 4 saved to: {OUT_DIR}")


def build_figure5_FGH() -> None:
    """New Figure 5: 2 rows × 2 cols — (A) Scatter Solidity-Volume, (B) Solidity, (C) Volume, (D) Voxel-voxel dist."""
    set_microscopy_style()

    df_group = pd.read_csv(RES_DIR / "group_analysis" / "group_metrics.csv")
    df_group['Time (min)'] = df_group['Time step'].apply(step_to_min)
    df_dist = pd.read_csv(RES_DIR / "group_analysis" / "group_distance_distributions.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel A: Solidity vs Volume scatter with confidence ellipses (top-left)
    df_last = df_group[df_group['Time step'] == 11].copy()
    for dex in DEXTRAN_LEVELS:
        subset = df_last[df_last['Dextran concentration'] == dex]
        color = DEXTRAN_PALETTE[dex]
        x_vals = subset['Volume'].to_numpy()
        y_vals = subset['Solidity'].to_numpy()
        ax_a.scatter(x_vals, y_vals, color=color, alpha=0.65, s=55,
                     label=f"{dex} wt%", zorder=3)
        _draw_confidence_ellipse(
            x_vals, y_vals, ax_a, n_std=1.5,
            facecolor=color, alpha=0.15,
            edgecolor=color, linewidth=2.0, linestyle='-',
            zorder=2,
        )
    ax_a.set_title("")
    ax_a.set_xlabel(r"Bright volume ($\mu m^3$)")
    ax_a.set_ylabel("Solidity")
    format_dextran_legend(ax_a, frameon=True)
    add_panel_label(ax_a, "A")

    # Panel B: solidity vs time (top-right)
    sns.lineplot(
        data=df_group, x='Time (min)', y='Solidity',
        hue='Dextran concentration', hue_order=DEXTRAN_LEVELS,
        ax=ax_b, palette=DEXTRAN_PALETTE, errorbar='sd', marker='o',
    )
    ax_b.set_title("")
    ax_b.set_xlabel("Time (min)")
    ax_b.set_ylabel("Solidity")
    format_dextran_legend(ax_b, loc='lower left')
    add_panel_label(ax_b, "B")

    # Panel C: bright volume vs time (bottom-left)
    sns.lineplot(
        data=df_group, x='Time (min)', y='Volume',
        hue='Dextran concentration', hue_order=DEXTRAN_LEVELS,
        ax=ax_c, palette=DEXTRAN_PALETTE, errorbar='sd',
    )
    ax_c.set_title("")
    ax_c.set_xlabel("Time (min)")
    ax_c.set_ylabel(r"Bright volume ($\mu m^3$)")
    format_dextran_legend(ax_c)
    add_panel_label(ax_c, "C")

    # Panel D: voxel-voxel distance distribution (bottom-right)
    df_dist_last = df_dist[df_dist['Time step'] == 11].copy().reset_index(drop=True)
    df_dist_last['_distribution_id'] = np.arange(len(df_dist_last))
    dist_cols = [c for c in df_dist_last.columns if c.startswith('Distance_')]
    distance_centers = np.array([float(re.search(r'Distance_([\d\.]+)', c).group(1)) for c in dist_cols])
    bin_width = float(np.diff(distance_centers).mean()) if len(distance_centers) > 1 else 1.0
    df_melted = df_dist_last.melt(
        id_vars=['Dextran concentration', '_distribution_id'], value_vars=dist_cols,
        var_name='Distance_Str', value_name='Count',
    )
    df_melted['Distance (um)'] = df_melted['Distance_Str'].apply(
        lambda x: float(re.search(r'Distance_([\d\.]+)', x).group(1))
    )
    totals = df_melted.groupby('_distribution_id')['Count'].transform('sum')
    df_melted['Density'] = np.where(totals > 0, df_melted['Count'] / (totals * bin_width), 0.0)
    sns.lineplot(
        data=df_melted, x='Distance (um)', y='Density',
        hue='Dextran concentration', hue_order=DEXTRAN_LEVELS,
        ax=ax_d, palette=DEXTRAN_PALETTE, errorbar='sd',
    )
    ax_d.set_title("")
    ax_d.set_xlabel(r"Voxel-voxel distance ($\mu m$)")
    ax_d.set_ylabel("Density")
    format_dextran_legend(ax_d)
    add_panel_label(ax_d, "D")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figure5_main.pdf", bbox_inches='tight')
    plt.savefig(OUT_DIR / "figure5_main.png", dpi=600, bbox_inches='tight')
    plt.close()
    print(f"[OK] Figure 5 saved to: {OUT_DIR}")


def _require_derived_microscopy() -> None:
    missing = [
        p for p in (
            RES_DIR / "brightness_analysis" / "brightness_metrics.csv",
            RES_DIR / "group_analysis" / "group_metrics.csv",
            RES_DIR / "group_analysis" / "group_distance_distributions.csv",
            RES_DIR / "cell_analysis" / "cell_metrics.csv",
        ) if not p.exists()
    ]
    if missing:
        listing = "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(
            "Cannot build microscopy figures because derived CSVs are missing:\n"
            f"{listing}"
        )


def _require_microscopy_images() -> None:
    if not IMG_DIR.exists():
        raise FileNotFoundError(
            f"Cannot build Figure 3 because raw microscopy images are missing:\n"
            f"  - {IMG_DIR}\n\n{FIGSHARE_HINT}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate microscopy Figures 3, 4 and 5.")
    parser.add_argument(
        "--only",
        choices=("3", "4", "5", "all"),
        default="all",
        help="Build only the selected figure (default: 4 and 5, then 3).",
    )
    args = parser.parse_args()
    _require_derived_microscopy()
    errors: list[str] = []

    if args.only in {"all", "4"}:
        build_figure4_IJ()
    if args.only in {"all", "5"}:
        build_figure5_FGH()
    if args.only in {"all", "3"}:
        try:
            _require_microscopy_images()
        except FileNotFoundError as exc:
            if args.only == "3":
                raise
            errors.append(str(exc))
        else:
            build_figure3_DABC()

    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
