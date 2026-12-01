# SPDX-License-Identifier: GPL-3.0-or-later
"""
Plot aggregated simulation results vs experimental data.
"""
import os
from pathlib import Path
import json
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import pyvista as pv  # type: ignore
    pv.OFF_SCREEN = True
except Exception:
    pv = None

try:
    from skimage.io import imread  # type: ignore
except Exception:
    imread = None


def cell_surface_mesh(labels: np.ndarray, cell_id: int):
    if pv is None:
        return None
    from skimage import measure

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
    ))
    faces_pv = np.column_stack((
        np.full(len(faces), 3, dtype=np.int64),
        faces.astype(np.int64),
    )).ravel()

    mesh = pv.PolyData(points, faces_pv)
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


def render_3d_snapshot(snapshot_path: str, output_path: str, colormap: str = 'tab20', max_instances: int = 500):
    """
    Render a 3D segmentation snapshot as a 2D PNG using PyVista.
    
    Args:
        snapshot_path: Path to the TIFF segmentation file (labels).
        output_path: Path to save the rendered PNG.
        colormap: Colormap for cell colors.
    """
    if pv is None:
        print(f"pyvista not available; skipping 3D render for {snapshot_path}")
        return False
    if imread is None:
        print(f"skimage not available; skipping 3D render for {snapshot_path}")
        return False

    labels = imread(snapshot_path)
    cell_ids = np.unique(labels)
    cell_ids = cell_ids[cell_ids > 0]
    
    if len(cell_ids) == 0:
        print(f"No cells found in {snapshot_path}")
        return False
    
    plotter = pv.Plotter(off_screen=True, window_size=(1200, 1200))
    plotter.set_background('white')
    cmap = plt.get_cmap(colormap)
    
    n_rendered = 0
    for i, cell_id in enumerate(cell_ids[:max_instances]):
        mesh = cell_surface_mesh(labels, int(cell_id))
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
            opacity=0.95,
            specular=0.40,
            specular_power=25,
        )
        n_rendered += 1
    
    if n_rendered == 0:
        plotter.close()
        print(f"No renderable cell surfaces found in {snapshot_path}")
        return False
    
    plotter.camera_position = 'iso'
    plotter.camera.azimuth = 45
    plotter.camera.elevation = 30
    
    plotter.screenshot(output_path)
    plotter.close()
    print(f"Saved 3D render: {output_path}")
    return True


def render_final_snapshots(config_path: str, num_runs: int, figures_dir: str = None, base_dir: str = None):
    """
    Render 3D snapshots from each run and create a combined figure.
    """
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(config_path))
    if figures_dir is None:
        figures_dir = base_dir
    
    # Load config to get output subdir
    with open(config_path, 'r') as f:
        config = json.load(f)
    output_subdir = config.get('growth_steppable_params', {}).get('outputdir', 'snapshots/')
    
    rendered_paths = []
    
    for i in range(num_runs):
        run_dir = os.path.join(base_dir, f'run_{i}')
        snapshots_dir = os.path.join(run_dir, output_subdir)
        
        if not os.path.exists(snapshots_dir):
            continue
        
        # Find the last snapshot (highest MCS number)
        snapshot_files = sorted(glob.glob(os.path.join(snapshots_dir, 'snapshot_*.tiff')))
        if not snapshot_files:
            continue
        
        last_snapshot = snapshot_files[-1]
        output_path = os.path.join(run_dir, 'final_3d_render.png')
        
        if render_3d_snapshot(last_snapshot, output_path):
            rendered_paths.append((i, output_path))
    
    # Create a combined figure with all renders
    if rendered_paths:
        n_renders = len(rendered_paths)
        cols = min(n_renders, 3)
        rows = (n_renders + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        if n_renders == 1:
            axes = [axes]
        else:
            axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
        
        for idx, (run_idx, render_path) in enumerate(rendered_paths):
            img = plt.imread(render_path)
            axes[idx].imshow(img)
            axes[idx].set_title(f'Run {run_idx}')
            axes[idx].axis('off')
        
        # Hide unused axes
        for idx in range(len(rendered_paths), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        combined_path = os.path.join(figures_dir, 'final_3d_renders_combined.png')
        plt.savefig(combined_path, dpi=150, bbox_inches='tight')
        plt.savefig(combined_path.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        print(f"Saved combined 3D renders: {combined_path}")


def _repo_root() -> str:
    return str(Path(__file__).resolve().parent.parent)


def _resolve_against_repo(path_val: str, config_dir: str) -> str:
    if os.path.isabs(path_val):
        return path_val
    root_candidate = os.path.abspath(os.path.join(_repo_root(), path_val))
    if os.path.exists(root_candidate):
        return root_candidate
    return os.path.abspath(os.path.join(config_dir, path_val))


def plot_aggregated(config_path: str, render_3d: bool = True, num_runs: int = None):
    """
    Generate comparison plots from aggregated batch run results.

    Args:
        config_path: Path to the base config.json used for the batch run.
        render_3d: Whether to generate 3D renders of final snapshots.
        num_runs: Number of runs (for 3D render). Auto-detected if None.
    """
    project_root = _repo_root()
    config_dir = os.path.dirname(os.path.abspath(config_path))

    # Load config to get experimental data paths
    with open(config_path, 'r') as f:
        config = json.load(f)

    growth_params = config.get('growth_steppable_params', {})
    dextran_concentration = growth_params.get('dextran_concentration', 0)
    derived_dir = os.path.join(
        project_root, 'data', 'derived', 'simulations', f'dextran_{dextran_concentration}'
    )
    # A config that sits next to its own aggregated CSVs (e.g. a new batch run
    # under work/) is analysed in place, with figures written beside it.
    # Published configs (configs/published/...) have no CSVs next to them and
    # fall back to the tracked derived CSVs and FigShare snapshots.
    own_results = os.path.exists(os.path.join(config_dir, 'metrics_time_series_mean.csv'))
    if own_results and os.path.abspath(config_dir) != os.path.abspath(derived_dir):
        base_dir = config_dir
        figures_dir = os.path.join(config_dir, 'figures')
    else:
        base_dir = derived_dir if os.path.isdir(derived_dir) else config_dir
        figures_dir = os.path.join(
            project_root, 'figures', 'output', 'si', f'dextran_{dextran_concentration}'
        )
    os.makedirs(figures_dir, exist_ok=True)

    group_data_path = _resolve_against_repo(
        growth_params.get('group_data_path', './group_metrics.csv'), config_dir
    )
    distance_data_path = _resolve_against_repo(
        growth_params.get('distance_data_path', './group_distance_distributions.csv'), config_dir
    )
    bacteria_data_path = _resolve_against_repo(
        growth_params.get('bacteria_data_path', './cell_metrics.csv'), config_dir
    )
    
    # Load experimental data
    exp_group_df = pd.read_csv(group_data_path)
    exp_distance_df = pd.read_csv(distance_data_path)
    exp_cell_df = pd.read_csv(bacteria_data_path)
    
    # Filter by dextran concentration
    exp_group_df = exp_group_df[exp_group_df['Dextran concentration'] == dextran_concentration]
    exp_distance_df = exp_distance_df[exp_distance_df['Dextran concentration'] == dextran_concentration]
    exp_cell_df = exp_cell_df[exp_cell_df['Dextran concentration'] == dextran_concentration]
    
    # Compute experimental time series (mean and std)
    kpsf = exp_cell_df['Volume'].mean()
    exp_mean_by_time = exp_group_df.groupby('Time step').mean(numeric_only=True)
    exp_std_by_time = exp_group_df.groupby('Time step').std(numeric_only=True)
    time_steps = exp_mean_by_time.index.values
    exp_time_seconds = (time_steps + 1) * 30 * 60
    exp_volume = exp_mean_by_time['Volume'].values / kpsf
    exp_volume_std = exp_std_by_time['Volume'].values / kpsf
    exp_solidity = exp_mean_by_time['Solidity'].values
    exp_solidity_std = exp_std_by_time['Solidity'].values
    
    # Convert experimental volume to CC3D units
    initial_major_length = growth_params.get('initial_major_length', 15.0)
    minor_length = growth_params.get('minor_length', 10.0)
    cc3d_initial_cell_volume = 0.25 * np.pi * minor_length**2 * (initial_major_length - minor_length) + np.pi * minor_length**3 / 6.0
    exp_volume_cc3d = exp_volume * cc3d_initial_cell_volume
    exp_volume_cc3d_std = exp_volume_std * cc3d_initial_cell_volume
    
    # Load aggregated simulation data
    metrics_all_path = os.path.join(base_dir, 'metrics_time_series_all.csv')
    metrics_mean_path = os.path.join(base_dir, 'metrics_time_series_mean.csv')
    dist_all_path = os.path.join(base_dir, 'distance_distributions_all.csv')
    dist_mean_path = os.path.join(base_dir, 'distance_distributions_mean.csv')
    approximation_all_path = os.path.join(base_dir, 'approximation_time_series_all.csv')
    approximation_mean_path = os.path.join(base_dir, 'approximation_time_series_mean.csv')
    
    if not os.path.exists(metrics_mean_path):
        print(f"Aggregated metrics not found at {metrics_mean_path}")
        return
    
    sim_metrics_all = pd.read_csv(metrics_all_path) if os.path.exists(metrics_all_path) else None
    sim_metrics_mean = pd.read_csv(metrics_mean_path)
    sim_dist_all = pd.read_csv(dist_all_path) if os.path.exists(dist_all_path) else None
    sim_dist_mean = pd.read_csv(dist_mean_path) if os.path.exists(dist_mean_path) else None
    sim_approximation_all = pd.read_csv(approximation_all_path) if os.path.exists(approximation_all_path) else None
    sim_approximation_mean = pd.read_csv(approximation_mean_path) if os.path.exists(approximation_mean_path) else None
    
    # Calculate std for error bands if all data available
    sim_metrics_std = None
    if sim_metrics_all is not None:
        sim_metrics_std = sim_metrics_all.groupby('mcs', as_index=False).std(numeric_only=True)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Aggregated Simulation vs Experimental Data', fontsize=14)
    
    # --- Subplot 1: Volume ---
    ax1 = axes[0]
    sim_time = sim_metrics_mean['mcs'].values
    sim_volume = sim_metrics_mean['total_volume'].values
    
    ax1.plot(sim_time, sim_volume, 'b-', linewidth=2, label='Simulation (mean)')
    if sim_metrics_std is not None and 'total_volume' in sim_metrics_std.columns:
        std_vol = sim_metrics_std['total_volume'].values
        ax1.fill_between(sim_time, sim_volume - std_vol, sim_volume + std_vol, 
                         alpha=0.3, color='blue', label='Simulation (±1 std)')
    
    ax1.plot(exp_time_seconds, exp_volume_cc3d, 'r--', linewidth=2, label='Experimental (mean)')
    ax1.fill_between(exp_time_seconds, exp_volume_cc3d - exp_volume_cc3d_std, exp_volume_cc3d + exp_volume_cc3d_std,
                     alpha=0.3, color='red', label='Experimental (±1 std)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Volume (voxels)')
    ax1.set_title('Colony Volume')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # --- Subplot 2: Solidity ---
    ax2 = axes[1]
    sim_solidity = sim_metrics_mean['solidity'].values
    
    ax2.plot(sim_time, sim_solidity, 'b-', linewidth=2, label='Simulation (mean)')
    if sim_metrics_std is not None and 'solidity' in sim_metrics_std.columns:
        std_sol = sim_metrics_std['solidity'].values
        ax2.fill_between(sim_time, sim_solidity - std_sol, sim_solidity + std_sol,
                         alpha=0.3, color='blue', label='Simulation (±1 std)')
    
    ax2.plot(exp_time_seconds, exp_solidity, 'r--', linewidth=2, label='Experimental (mean)')
    ax2.fill_between(exp_time_seconds, exp_solidity - exp_solidity_std, exp_solidity + exp_solidity_std,
                     alpha=0.3, color='red', label='Experimental (±1 std)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Solidity')
    ax2.set_title('Colony Solidity')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # --- Subplot 3: Distance Distribution (final time point) ---
    ax3 = axes[2]
    
    if sim_dist_mean is not None and not sim_dist_mean.empty:
        # Get the last time point (times are aligned: mcs = exp_time_seconds)
        last_mcs = sim_dist_mean['mcs'].max()
        sim_dist_last = sim_dist_mean[sim_dist_mean['mcs'] == last_mcs]
        
        # Extract bin columns and centers
        bin_cols = [c for c in sim_dist_mean.columns if c.startswith('bin_')]
        bin_centers = []
        for col in bin_cols:
            match = re.search(r'bin_\d+_([\d\.]+)', col)
            if match:
                bin_centers.append(float(match.group(1)))
        bin_centers = np.array(bin_centers)
        
        if len(bin_cols) > 0 and len(sim_dist_last) > 0:
            sim_hist = sim_dist_last[bin_cols].values.flatten()
            ax3.plot(bin_centers, sim_hist, 'b-o', linewidth=2, markersize=4, label=f'Simulation (t={int(last_mcs)}s)')
            
            # Get experimental distribution at same time (times are aligned)
            exp_distance_cols = [col for col in exp_distance_df.columns if 'Distance' in col]
            exp_dist_mean_by_time = exp_distance_df.groupby('Time step')[exp_distance_cols].mean()
            
            # Convert mcs to time step index: time_step = mcs / 1800 - 1
            exp_time_step = int(last_mcs / 1800) - 1
            if exp_time_step in exp_dist_mean_by_time.index:
                exp_dist = exp_dist_mean_by_time.loc[exp_time_step].values
                
                # Normalize experimental distribution
                total_freq = np.sum(exp_dist)
                if total_freq > 0 and len(bin_centers) > 1:
                    bin_width = bin_centers[1] - bin_centers[0]
                    exp_dist = exp_dist / (total_freq * bin_width)
                
                if len(exp_dist) == len(bin_centers):
                    ax3.plot(bin_centers, exp_dist, 'r--x', linewidth=2, markersize=4, 
                            label=f'Experimental (t={int(last_mcs)}s)')
    
    ax3.set_xlabel('Distance (voxels)')
    ax3.set_ylabel('Probability Density')
    ax3.set_title('Distance Distribution (Final)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    output_path = os.path.join(figures_dir, 'aggregated_comparison.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved aggregated comparison plot: {output_path}")
    
    # Also save a PDF version
    output_pdf = os.path.join(figures_dir, 'aggregated_comparison.pdf')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Aggregated Simulation vs Experimental Data', fontsize=14)
    
    # Recreate plots for PDF
    ax1 = axes[0]
    ax1.plot(sim_time, sim_volume, 'b-', linewidth=2, label='Simulation (mean)')
    if sim_metrics_std is not None and 'total_volume' in sim_metrics_std.columns:
        std_vol = sim_metrics_std['total_volume'].values
        ax1.fill_between(sim_time, sim_volume - std_vol, sim_volume + std_vol, 
                         alpha=0.3, color='blue', label='Simulation (±1 std)')
    ax1.plot(exp_time_seconds, exp_volume_cc3d, 'r--', linewidth=2, label='Experimental (mean)')
    ax1.fill_between(exp_time_seconds, exp_volume_cc3d - exp_volume_cc3d_std, exp_volume_cc3d + exp_volume_cc3d_std,
                     alpha=0.3, color='red', label='Experimental (±1 std)')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Volume (voxels)')
    ax1.set_title('Colony Volume')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2 = axes[1]
    ax2.plot(sim_time, sim_solidity, 'b-', linewidth=2, label='Simulation (mean)')
    if sim_metrics_std is not None and 'solidity' in sim_metrics_std.columns:
        std_sol = sim_metrics_std['solidity'].values
        ax2.fill_between(sim_time, sim_solidity - std_sol, sim_solidity + std_sol,
                         alpha=0.3, color='blue', label='Simulation (±1 std)')
    ax2.plot(exp_time_seconds, exp_solidity, 'r--', linewidth=2, label='Experimental (mean)')
    ax2.fill_between(exp_time_seconds, exp_solidity - exp_solidity_std, exp_solidity + exp_solidity_std,
                     alpha=0.3, color='red', label='Experimental (±1 std)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Solidity')
    ax2.set_title('Colony Solidity')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3 = axes[2]
    if sim_dist_mean is not None and not sim_dist_mean.empty:
        last_mcs = sim_dist_mean['mcs'].max()
        sim_dist_last = sim_dist_mean[sim_dist_mean['mcs'] == last_mcs]
        bin_cols = [c for c in sim_dist_mean.columns if c.startswith('bin_')]
        bin_centers = []
        for col in bin_cols:
            match = re.search(r'bin_\d+_([\d\.]+)', col)
            if match:
                bin_centers.append(float(match.group(1)))
        bin_centers = np.array(bin_centers)
        
        if len(bin_cols) > 0 and len(sim_dist_last) > 0:
            sim_hist = sim_dist_last[bin_cols].values.flatten()
            ax3.plot(bin_centers, sim_hist, 'b-o', linewidth=2, markersize=4, label=f'Simulation (t={int(last_mcs)}s)')
            
            exp_distance_cols = [col for col in exp_distance_df.columns if 'Distance' in col]
            exp_dist_mean_by_time = exp_distance_df.groupby('Time step')[exp_distance_cols].mean()
            exp_time_step = int(last_mcs / 1800) - 1
            if exp_time_step in exp_dist_mean_by_time.index:
                exp_dist = exp_dist_mean_by_time.loc[exp_time_step].values
                total_freq = np.sum(exp_dist)
                if total_freq > 0 and len(bin_centers) > 1:
                    bin_width = bin_centers[1] - bin_centers[0]
                    exp_dist = exp_dist / (total_freq * bin_width)
                if len(exp_dist) == len(bin_centers):
                    ax3.plot(bin_centers, exp_dist, 'r--x', linewidth=2, markersize=4, 
                            label=f'Experimental (t={int(last_mcs)}s)')
    ax3.set_xlabel('Distance (voxels)')
    ax3.set_ylabel('Probability Density')
    ax3.set_title('Distance Distribution (Final)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_pdf, bbox_inches='tight')
    plt.close()
    print(f"Saved aggregated comparison PDF: {output_pdf}")
    
    # Plot per-run solidity comparison
    if sim_metrics_all is not None:
        plot_per_run_solidity(figures_dir, sim_metrics_all, exp_time_seconds, exp_solidity, exp_solidity_std)

    # Plot per-run distance distributions
    if sim_dist_all is not None:
        plot_per_run_distances(figures_dir, sim_dist_all, exp_distance_df, exp_time_seconds)

    # Plot V_gyr / V approximation analysis
    if sim_approximation_mean is not None:
        plot_approximation_analysis(figures_dir, sim_approximation_mean, sim_approximation_all)

    # Render 3D snapshots if requested (official run_* folders under base_dir).
    if render_3d:
        run_dirs = glob.glob(os.path.join(base_dir, 'run_*'))
        if num_runs is None:
            num_runs = len(run_dirs)
        has_snaps = any(
            glob.glob(os.path.join(rd, 'snapshots', 'snapshot_*.tiff'))
            or glob.glob(os.path.join(rd, 'snapshot_*.tiff'))
            for rd in run_dirs
        )
        if not has_snaps:
            raise FileNotFoundError(
                "Cannot build the SI 3D render panel because official simulation "
                f"snapshots are missing under:\n  - {base_dir}/run_*/snapshots/\n"
                "Unpack the FigShare archive (DOI to come) into "
                "data/derived/simulations/dextran_{0,1,2}/run_*/ as described in "
                "data/raw/README.md. Use --no-3d to generate only the per-run "
                "solidity and distance panels from the aggregated CSVs."
            )
        if pv is None:
            raise RuntimeError("PyVista is required to render SI 3D snapshots.")
        render_final_snapshots(config_path, num_runs, figures_dir=figures_dir, base_dir=base_dir)


def plot_approximation_analysis(base_dir: str, approximation_mean: pd.DataFrame,
                                approximation_all: pd.DataFrame = None):
    """
    Plot the V_gyr / V approximation from the dedicated approximation time series.
    """
    required_cols = {'mcs', 'colony_volume', 'v_gyr', 'approximation_error'}
    if approximation_mean.empty or not required_cols.issubset(approximation_mean.columns):
        return

    mean_df = approximation_mean.copy()
    mean_df['vgyr_over_v'] = mean_df['v_gyr'] / mean_df['colony_volume']

    std_df = None
    if approximation_all is not None and not approximation_all.empty and required_cols.issubset(approximation_all.columns):
        all_df = approximation_all.copy()
        all_df['vgyr_over_v'] = all_df['v_gyr'] / all_df['colony_volume']
        std_df = all_df.groupby('mcs', as_index=False).std(numeric_only=True)

    time = mean_df['mcs'].values
    colony_volume = mean_df['colony_volume'].values
    v_gyr = mean_df['v_gyr'].values
    ratio = mean_df['vgyr_over_v'].values
    error = mean_df['approximation_error'].values

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    fig.suptitle(r'Approximation $V_{\mathrm{gyr}} / V$', fontsize=14)

    ax = axes[0]
    ax.plot(time, colony_volume, 'k-', linewidth=2, label=r'$V$')
    ax.plot(time, v_gyr, 'b-', linewidth=2, label=r'$V_{\mathrm{gyr}}$')
    if std_df is not None:
        ax.fill_between(time, colony_volume - std_df['colony_volume'].values,
                        colony_volume + std_df['colony_volume'].values,
                        color='black', alpha=0.15)
        ax.fill_between(time, v_gyr - std_df['v_gyr'].values,
                        v_gyr + std_df['v_gyr'].values,
                        color='blue', alpha=0.2)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Volume (voxels)')
    ax.set_title(r'$V$ and $V_{\mathrm{gyr}}$')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(time, ratio, 'b-', linewidth=2)
    if std_df is not None and 'vgyr_over_v' in std_df.columns:
        std_ratio = std_df['vgyr_over_v'].values
        ax.fill_between(time, ratio - std_ratio, ratio + std_ratio, color='blue', alpha=0.2)
    ax.axhline(1.0, color='black', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(r'$V_{\mathrm{gyr}} / V$')
    ax.set_title('Volume ratio')
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(time, error, 'b-', linewidth=2)
    if std_df is not None and 'approximation_error' in std_df.columns:
        std_error = std_df['approximation_error'].values
        ax.fill_between(time, error - std_error, error + std_error, color='blue', alpha=0.2)
    ax.axhline(0.0, color='black', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel(r'$(V_{\mathrm{gyr}} - V) / V$')
    ax.set_title('Relative error')
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    ax.plot(colony_volume, v_gyr, 'b-', linewidth=2, label='Simulation mean')
    min_val = min(np.nanmin(colony_volume), np.nanmin(v_gyr))
    max_val = max(np.nanmax(colony_volume), np.nanmax(v_gyr))
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5,
            label=r'$V_{\mathrm{gyr}} = V$')
    ax.set_xlabel(r'$V$ (voxels)')
    ax.set_ylabel(r'$V_{\mathrm{gyr}}$ (voxels)')
    ax.set_title('Parametric comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = os.path.join(base_dir, 'approximation_vgyr_over_v.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved approximation plot: {output_path}")

    if approximation_all is not None and not approximation_all.empty and {'run', *required_cols}.issubset(approximation_all.columns):
        plot_approximation_per_run(base_dir, mean_df, approximation_all)


def plot_approximation_per_run(base_dir: str, approximation_mean: pd.DataFrame,
                               approximation_all: pd.DataFrame):
    """
    Plot per-run V_gyr / V ratio and relative error.
    """
    all_df = approximation_all.copy()
    all_df['vgyr_over_v'] = all_df['v_gyr'] / all_df['colony_volume']
    runs = sorted(all_df['run'].unique())

    if len(runs) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(runs)))

    for idx, run in enumerate(runs):
        run_df = all_df[all_df['run'] == run]
        axes[0].plot(run_df['mcs'], run_df['vgyr_over_v'], color=colors[idx],
                     linewidth=1.2, alpha=0.8, label=f'Run {run}')
        axes[1].plot(run_df['mcs'], run_df['approximation_error'], color=colors[idx],
                     linewidth=1.2, alpha=0.8, label=f'Run {run}')

    axes[0].plot(approximation_mean['mcs'], approximation_mean['vgyr_over_v'],
                 'k-', linewidth=2.5, label='Mean')
    axes[0].axhline(1.0, color='black', linestyle='--', linewidth=1.2)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel(r'$V_{\mathrm{gyr}} / V$')
    axes[0].set_title('Ratio per run')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(approximation_mean['mcs'], approximation_mean['approximation_error'],
                 'k-', linewidth=2.5, label='Mean')
    axes[1].axhline(0.0, color='black', linestyle='--', linewidth=1.2)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel(r'$(V_{\mathrm{gyr}} - V) / V$')
    axes[1].set_title('Relative error per run')
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=min(len(labels), 6), fontsize=8)
    plt.tight_layout(rect=(0, 0, 1, 0.9))

    output_path = os.path.join(base_dir, 'approximation_per_run.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved per-run approximation plot: {output_path}")


def plot_per_run_solidity(base_dir: str, sim_metrics_all: pd.DataFrame, 
                          exp_time_seconds: np.ndarray, exp_solidity: np.ndarray, 
                          exp_solidity_std: np.ndarray):
    """
    Plot solidity for each individual run vs experimental data.
    """
    runs = sorted(sim_metrics_all['run'].unique())
    n_runs = len(runs)
    
    if n_runs == 0:
        return
    
    # Create figure with subplot for each run
    cols = min(n_runs, 3)
    rows = (n_runs + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_runs))
    
    for idx, run in enumerate(runs):
        ax = axes[idx]
        run_data = sim_metrics_all[sim_metrics_all['run'] == run]
        
        # Plot simulation
        ax.plot(run_data['mcs'], run_data['solidity'], '-', color=colors[idx], 
                linewidth=1.5, label=f'Run {run}')
        
        # Plot experimental with std band
        ax.plot(exp_time_seconds, exp_solidity, 'k--', linewidth=1.5, label='Experimental')
        ax.fill_between(exp_time_seconds, exp_solidity - exp_solidity_std, 
                        exp_solidity + exp_solidity_std, alpha=0.2, color='gray')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Solidity')
        ax.set_title(f'Run {run}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    # Hide unused axes
    for idx in range(n_runs, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    output_path = os.path.join(base_dir, 'solidity_per_run.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved per-run solidity plot: {output_path}")


def plot_per_run_distances(base_dir: str, sim_dist_all: pd.DataFrame,
                           exp_distance_df: pd.DataFrame, exp_time_seconds: np.ndarray):
    """
    Plot distance distributions for each individual run at final time point.
    """
    runs = sorted(sim_dist_all['run'].unique())
    n_runs = len(runs)
    
    if n_runs == 0:
        return
    
    # Extract bin columns and centers
    bin_cols = [c for c in sim_dist_all.columns if c.startswith('bin_')]
    if not bin_cols:
        return
    
    bin_centers = []
    for col in bin_cols:
        match = re.search(r'bin_\d+_([\d\.]+)', col)
        if match:
            bin_centers.append(float(match.group(1)))
    bin_centers = np.array(bin_centers)
    
    if len(bin_centers) == 0:
        return
    
    # Get experimental distribution columns
    exp_distance_cols = [col for col in exp_distance_df.columns if 'Distance' in col]
    exp_dist_mean_by_time = exp_distance_df.groupby('Time step')[exp_distance_cols].mean()
    
    # Create figure
    cols = min(n_runs, 3)
    rows = (n_runs + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows), squeeze=False)
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_runs))
    
    for idx, run in enumerate(runs):
        ax = axes[idx]
        run_data = sim_dist_all[sim_dist_all['run'] == run]
        
        # Get last time point for this run
        last_mcs = run_data['mcs'].max()
        run_dist_last = run_data[run_data['mcs'] == last_mcs]
        
        if len(run_dist_last) == 0:
            continue
        
        sim_hist = run_dist_last[bin_cols].values.flatten()
        
        # Plot simulation
        ax.plot(bin_centers, sim_hist, '-o', color=colors[idx], linewidth=1.5, 
                markersize=3, label=f'Run {run}')
        
        # Get experimental at same time (times are aligned)
        exp_time_step = int(last_mcs / 1800) - 1
        if exp_time_step in exp_dist_mean_by_time.index:
            exp_dist = exp_dist_mean_by_time.loc[exp_time_step].values
            
            # Normalize experimental
            total_freq = np.sum(exp_dist)
            if total_freq > 0 and len(bin_centers) > 1:
                bin_width = bin_centers[1] - bin_centers[0]
                exp_dist = exp_dist / (total_freq * bin_width)
            
            if len(exp_dist) == len(bin_centers):
                ax.plot(bin_centers, exp_dist, 'k--x', linewidth=1.5, markersize=3, 
                       label=f'Exp (t={int(last_mcs)}s)')
        
        ax.set_xlabel('Distance (voxels)')
        ax.set_ylabel('Probability Density')
        ax.set_title(f'Run {run} (t={int(last_mcs)}s)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused axes
    for idx in range(n_runs, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    output_path = os.path.join(base_dir, 'distance_distribution_per_run.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.savefig(output_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f"Saved per-run distance distribution plot: {output_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Plot aggregated simulation results and SI panels.')
    parser.add_argument('config', type=str, help='Path to a published default_config.json')
    parser.add_argument('--no-3d', action='store_true', help='Skip 3D renders (Figures S2D/S3D/S4D); still build per-run solidity and distance panels.')
    args = parser.parse_args()

    plot_aggregated(args.config, render_3d=not args.no_3d)
