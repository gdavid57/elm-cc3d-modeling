# SPDX-License-Identifier: GPL-3.0-or-later
import os
import json
import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    from generate_simulation_sm_plots import plot_aggregated
except Exception:
    try:
        import sys
        sys.path.insert(0, os.path.join(REPO_ROOT, 'figures'))
        from generate_simulation_sm_plots import plot_aggregated
    except Exception:
        plot_aggregated = None


def run_single(config_path: str, run_index: int, max_workers_env: bool = False) -> dict:
    with open(config_path, 'r') as f:
        cfg = json.load(f)

    base_dir = os.path.dirname(config_path)
    out_base = os.path.join(base_dir, f"run_{run_index}")

    # Prepare per-run output directories
    growth_params = cfg.get('growth_steppable_params', {})
    output_subdir = growth_params.get('outputdir', 'snapshots/')
    run_output_dir = os.path.join(out_base, output_subdir)
    run_tracking_dir = os.path.join(out_base, 'tracking')

    os.makedirs(run_output_dir, exist_ok=True)
    os.makedirs(run_tracking_dir, exist_ok=True)

    # Resolve experimental data paths: repo-root relative first, then config dir.
    for key in ['group_data_path', 'distance_data_path', 'bacteria_data_path']:
        if key in growth_params:
            p = growth_params[key]
            if not os.path.isabs(p):
                root_candidate = os.path.abspath(os.path.join(REPO_ROOT, p))
                if os.path.exists(root_candidate):
                    growth_params[key] = root_candidate
                else:
                    growth_params[key] = os.path.abspath(os.path.join(base_dir, p))

    # Inject per-run outputdir and seed
    cfg['growth_steppable_params']['outputdir'] = output_subdir
    if 'simulation_params' not in cfg:
        cfg['simulation_params'] = {}
    cfg['simulation_params']['random_seed'] = int(run_index)

    # Write a temp config for this run
    temp_cfg_path = os.path.abspath(os.path.join(out_base, 'config.json'))
    os.makedirs(out_base, exist_ok=True)
    with open(temp_cfg_path, 'w') as f:
        json.dump(cfg, f, indent=2)

    # Launch simulation
    cmd = [
        'python',
        os.path.join(os.path.dirname(__file__), 'simulate_gel_bacteria_system.py'),
        temp_cfg_path
    ]
    env = os.environ.copy()
    # Optionally restrict threads if desired
    if max_workers_env:
        env['OMP_NUM_THREADS'] = '1'
        env['MKL_NUM_THREADS'] = '1'
        env['OPENBLAS_NUM_THREADS'] = '1'

    result = subprocess.run(cmd, cwd=os.path.dirname(__file__), env=env)
    return {
        'run_index': run_index,
        'returncode': result.returncode,
        'run_dir': out_base
    }


def aggregate_runs(base_config_path: str, num_runs: int):
    base_dir = os.path.dirname(base_config_path)

    # Read base config to learn output subdir name
    try:
        with open(base_config_path, 'r') as f:
            base_cfg = json.load(f)
        output_subdir = base_cfg.get('growth_steppable_params', {}).get('outputdir', 'snapshots/')
    except Exception:
        output_subdir = 'snapshots/'

    # Aggregate metrics_time_series.csv from run_i/<output_subdir>/
    metrics_list = []
    for i in range(num_runs):
        run_dir = os.path.join(base_dir, f'run_{i}')
        metrics_path = os.path.join(run_dir, output_subdir, 'metrics_time_series.csv')
        if os.path.exists(metrics_path):
            df = pd.read_csv(metrics_path)
            df['run'] = i
            metrics_list.append(df)
            print(f"Found metrics for run {i}: {metrics_path}")
    if metrics_list:
        all_metrics = pd.concat(metrics_list, ignore_index=True)
        mean_metrics = all_metrics.groupby('mcs', as_index=False).mean(numeric_only=True)
        mean_path = os.path.join(base_dir, 'metrics_time_series_mean.csv')
        all_path = os.path.join(base_dir, 'metrics_time_series_all.csv')
        mean_metrics.to_csv(mean_path, index=False)
        all_metrics.to_csv(all_path, index=False)
        print(f"Wrote metrics aggregates: {mean_path} and {all_path}")
    else:
        print(f"No per-run metrics found under {base_dir}/run_*/{output_subdir}metrics_time_series.csv")

    # Aggregate approximation-specific time series from run_i/<output_subdir>/
    approximation_list = []
    for i in range(num_runs):
        run_dir = os.path.join(base_dir, f'run_{i}')
        approximation_path = os.path.join(run_dir, output_subdir, 'approximation_time_series.csv')
        if os.path.exists(approximation_path):
            df = pd.read_csv(approximation_path)
            df['run'] = i
            approximation_list.append(df)
            print(f"Found approximation metrics for run {i}: {approximation_path}")
    if approximation_list:
        all_approximation = pd.concat(approximation_list, ignore_index=True)
        mean_approximation = all_approximation.groupby('mcs', as_index=False).mean(numeric_only=True)
        all_path = os.path.join(base_dir, 'approximation_time_series_all.csv')
        mean_path = os.path.join(base_dir, 'approximation_time_series_mean.csv')
        all_approximation.to_csv(all_path, index=False)
        mean_approximation.to_csv(mean_path, index=False)

        approximation_summary = (
            all_approximation
            .groupby('run', as_index=False)
            .agg(
                n_samples=('approximation_error', 'count'),
                mean_error=('approximation_error', 'mean'),
                std_error=('approximation_error', 'std'),
                mean_abs_error=('approximation_abs_error', 'mean'),
                max_abs_error=('approximation_abs_error', 'max')
            )
        )
        summary_all_path = os.path.join(base_dir, 'approximation_summary_all.csv')
        summary_mean_path = os.path.join(base_dir, 'approximation_summary_mean.csv')
        approximation_summary.to_csv(summary_all_path, index=False)
        approximation_summary.mean(numeric_only=True).to_frame().T.to_csv(summary_mean_path, index=False)
        print(f"Wrote approximation aggregates: {mean_path}, {all_path}, {summary_mean_path} and {summary_all_path}")
    else:
        print(f"No per-run approximation metrics found under {base_dir}/run_*/{output_subdir}approximation_time_series.csv")

    # Aggregate distance distributions from run_i/<output_subdir>/
    dists_list = []
    for i in range(num_runs):
        run_dir = os.path.join(base_dir, f'run_{i}')
        dist_path = os.path.join(run_dir, output_subdir, 'distance_distributions.csv')
        if os.path.exists(dist_path):
            df = pd.read_csv(dist_path)
            df['run'] = i
            dists_list.append(df)
            print(f"Found distance distributions for run {i}: {dist_path}")
    if dists_list:
        all_dists = pd.concat(dists_list, ignore_index=True)
        # Average only histogram columns, keep mcs by grouping
        hist_cols = [c for c in all_dists.columns if c.startswith('bin_')]
        mean_dists = all_dists.groupby('mcs', as_index=False)[hist_cols].mean()
        mean_path = os.path.join(base_dir, 'distance_distributions_mean.csv')
        all_path = os.path.join(base_dir, 'distance_distributions_all.csv')
        mean_dists.to_csv(mean_path, index=False)
        all_dists.to_csv(all_path, index=False)
        print(f"Wrote distance aggregates: {mean_path} and {all_path}")
    else:
        print(f"No per-run distance distributions found under {base_dir}/run_*/{output_subdir}distance_distributions.csv")


def main():
    parser = argparse.ArgumentParser(description='Run N simulations in parallel and aggregate results.')
    parser.add_argument('config', type=str, help='Path to base config.json')
    parser.add_argument('-n', '--num-runs', type=int, default=4, help='Number of runs')
    parser.add_argument('-j', '--jobs', type=int, default=2, help='Parallel jobs')
    parser.add_argument('--single-thread-libs', action='store_true', help='Force math libs to single thread per run')
    parser.add_argument('--plot', action='store_true', help='Generate aggregated comparison multiplot after aggregation')
    parser.add_argument('--plot-only', action='store_true', help='Skip simulations, only aggregate existing results and plot')
    parser.add_argument('--no-3d', action='store_true', help='Skip 3D rendering of final snapshots')
    args = parser.parse_args()

    if not args.plot_only:
        # Run simulations
        futures = []
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            for i in range(args.num_runs):
                futures.append(ex.submit(run_single, args.config, i, args.single_thread_libs))
            for fut in as_completed(futures):
                res = fut.result()
                print(f"Run {res['run_index']} finished with code {res['returncode']}")
    else:
        print(f"Skipping simulations (--plot-only mode)")

    aggregate_runs(args.config, args.num_runs)

    if args.plot or args.plot_only:
        if plot_aggregated is None:
            print('Plotting module not available. Ensure generate_simulation_sm_plots.py is present.')
        else:
            plot_aggregated(args.config, render_3d=not args.no_3d, num_runs=args.num_runs)

    print('Aggregation complete.')


if __name__ == '__main__':
    main()
