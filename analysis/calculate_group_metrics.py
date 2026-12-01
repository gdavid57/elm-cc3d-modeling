# SPDX-License-Identifier: GPL-3.0-or-later
import os
import glob
import re
import numpy as np
import tifffile
import pandas as pd
from pathlib import Path
from scipy.spatial import ConvexHull, distance
import warnings

# --- Configuration ---
RESOLUTIONS = np.array([0.33, 0.11, 0.11]) # Z, Y, X resolution in µm
VOXEL_VOLUME = np.prod(RESOLUTIONS)
MAX_POINTS_PDIST = 5000 # Max points for intra-instance distance calculation
BINS_PDIST = np.linspace(0, 20, 50) # Bins for intra-instance distance histogram (µm)
BIN_WIDTH_PDIST = BINS_PDIST[1] - BINS_PDIST[0]
MIN_VOXELS_FOR_HULL = 4 # Need at least N+1 points for N-dim convex hull

# Suppress specific warnings during convex hull calculation if needed
warnings.filterwarnings("ignore", message="QhullWarning: QH6013")

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGSHARE_HINT = (
    "Unpack the FigShare confocal stacks into data/raw/microscopy/images/ "
    "(DOI to come). See data/raw/README.md."
)

def calculate_instance_properties(coords_scaled):
    """
    Calculates volume, convex hull volume, solidity, and sphericity for scaled coordinates.
    Returns NaNs if calculation is not possible (e.g., too few points for hull).
    """
    instance_volume = len(coords_scaled) * VOXEL_VOLUME

    if len(coords_scaled) < MIN_VOXELS_FOR_HULL:
        return instance_volume, np.nan, np.nan, np.nan

    try:
        hull = ConvexHull(coords_scaled, qhull_options='QJ') # QJ for robustness
        convex_hull_volume = hull.volume
        convex_hull_surface_area = hull.area
    except Exception: # Catches QhullError and others
        return instance_volume, np.nan, np.nan, np.nan

    if convex_hull_volume == 0: # Avoid division by zero
        return instance_volume, convex_hull_volume, np.nan, np.nan

    solidity = instance_volume / convex_hull_volume
    solidity = np.clip(solidity, 0, 1)

    # Sphericity: (pi^(1/3) * (6 * V_instance)^(2/3)) / A_convex_hull
    if convex_hull_surface_area <= 0:
         sphericity = np.nan
    else:
        sphericity = (np.pi**(1/3) * (6 * convex_hull_volume)**(2/3)) / convex_hull_surface_area
        sphericity = np.clip(sphericity, 0, 1)

    return instance_volume, convex_hull_volume, solidity, sphericity

def calculate_intra_instance_distances(coords_scaled):
    """
    Calculates pairwise distances within an instance (subsampling if needed)
    and returns the histogram counts.
    """
    n_points = len(coords_scaled)
    if n_points < 2:
        return np.zeros(len(BINS_PDIST) - 1, dtype=np.int64) # Return empty histogram

    # Randomly sample points if necessary
    if n_points > MAX_POINTS_PDIST:
        indices = np.random.choice(n_points, size=MAX_POINTS_PDIST, replace=False)
        coords_sampled = coords_scaled[indices]
    else:
        coords_sampled = coords_scaled

    if len(coords_sampled) < 2: # Should not happen if n_points >= 2, but safety check
        return np.zeros(len(BINS_PDIST) - 1, dtype=np.int64)

    distances = distance.pdist(coords_sampled)
    counts, _ = np.histogram(distances, bins=BINS_PDIST)
    return counts

def process_instance_file(instance_file_path):
    """
    Loads an instance segmentation file, processes each instance,
    and returns metrics and distance histogram counts for each instance.
    """
    print(f"  Processing file: {os.path.basename(instance_file_path)}")
    try:
        instance_labels = tifffile.imread(instance_file_path)
    except Exception as e:
        print(f"    Error reading file {instance_file_path}: {e}")
        return [], []

    unique_labels = np.unique(instance_labels)
    instance_labels_present = unique_labels[unique_labels != 0]

    if len(instance_labels_present) == 0:
        return [], []

    instance_metrics = []
    instance_distributions = []

    for label in instance_labels_present:
        coords = np.argwhere(instance_labels == label)
        coords_scaled = coords * RESOLUTIONS # Apply resolution scaling

        vol, ch_vol, solidity, sphericity = calculate_instance_properties(coords_scaled)
        dist_counts = calculate_intra_instance_distances(coords_scaled)

        instance_metrics.append({
            'Group label': label,
            'Volume': vol,
            'Convex Hull Volume': ch_vol,
            'Solidity': solidity,
            'Sphericity': sphericity
        })
        
        instance_distributions.append({
            'Group label': label,
            'Distance Distribution': dist_counts
        })

    return instance_metrics, instance_distributions

def main():
    # Create output directory
    output_dir = str(REPO_ROOT / 'data' / 'derived' / 'microscopy' / 'group_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Calculate bin centers for the distance distribution
    bin_centers = (BINS_PDIST[:-1] + BINS_PDIST[1:]) / 2

    # Initialize lists to store all data
    all_metrics = []
    all_distributions = []

    # Find all dextran directories
    root_dir = str(REPO_ROOT / 'data' / 'raw' / 'microscopy' / 'images')
    found_dextran_dirs = sorted(glob.glob(os.path.join(root_dir, 'dextran_*')))
    if not found_dextran_dirs:
        raise SystemExit(
            f"No microscopy images found under {root_dir}.\n{FIGSHARE_HINT}"
        )

    for dextran_dir in found_dextran_dirs:
        dextran_name = os.path.basename(dextran_dir)
        # Extract concentration from "dextran_N"
        dextran_match = re.search(r'dextran_(\d+)', dextran_name)
        dextran_conc = float(dextran_match.group(1)) if dextran_match else np.nan
        
        print(f"\nProcessing Condition: {dextran_name} (Conc: {dextran_conc}%)")

        # Find all sample directories in this dextran folder
        sample_dirs = sorted(glob.glob(os.path.join(dextran_dir, 'sample_*')))
        
        for sample_dir in sample_dirs:
            series_name = os.path.basename(sample_dir)
            print(f"  Processing Sample: {series_name}")

            # Find all group instance files for this sample
            all_instance_files = sorted(glob.glob(os.path.join(sample_dir, '*_group_instances.tiff')))
            if not all_instance_files:
                print(f"    No '*_group_instances.tiff' files found.")
                continue

            time_step_pattern = re.compile(r'_t(\d+)_group_instances\.tiff$')

            for instance_file in all_instance_files:
                # Extract time step
                time_match = time_step_pattern.search(os.path.basename(instance_file))
                
                if not time_match:
                    continue
                    
                time_step = int(time_match.group(1))
            
                # Process the file
                metrics, distributions = process_instance_file(instance_file)
                
                # Add metadata to metrics
                for metric in metrics:
                    metric.update({
                        'Dextran concentration': dextran_conc,
                        'Series': series_name,
                        'Time step': time_step
                    })
                    all_metrics.append(metric)
                
                # Add metadata to distributions
                for dist in distributions:
                    dist_data = {
                        'Dextran concentration': dextran_conc,
                        'Series': series_name,
                        'Time step': time_step,
                        'Group label': dist['Group label']
                    }
                    # Add distance distribution bins
                    for i, count in enumerate(dist['Distance Distribution']):
                        dist_data[f'Distance_{bin_centers[i]:.2f}µm'] = count
                    all_distributions.append(dist_data)

    # Convert to DataFrames and save to CSV
    metrics_df = pd.DataFrame(all_metrics)
    distributions_df = pd.DataFrame(all_distributions)
    
    # Save to CSV
    metrics_df.to_csv(os.path.join(output_dir, 'group_metrics.csv'), index=False)
    distributions_df.to_csv(os.path.join(output_dir, 'group_distance_distributions.csv'), index=False)
    
    print(f"\nSaved metrics to {os.path.join(output_dir, 'group_metrics.csv')}")
    print(f"Saved distributions to {os.path.join(output_dir, 'group_distance_distributions.csv')}")

if __name__ == "__main__":
    main() 