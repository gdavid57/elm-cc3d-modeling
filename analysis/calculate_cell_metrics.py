# SPDX-License-Identifier: GPL-3.0-or-later
import os
import glob
import re
import numpy as np
import tifffile
import pandas as pd
from pathlib import Path
from skimage.measure import regionprops, label

# --- Configuration ---
RESOLUTIONS = np.array([0.33, 0.11, 0.11]) # Z, Y, X resolution in µm
VOXEL_VOLUME = np.prod(RESOLUTIONS)
MAX_ASPECT_RATIO_TIME_STEPS = 12 # Only calculate aspect ratio for early time steps

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGSHARE_HINT = (
    "Unpack the FigShare confocal stacks into data/raw/microscopy/images/ "
    "(DOI to come). See data/raw/README.md."
)

def calculate_xy_aspect_ratio(instance_labels, cell_label):
    """
    Calculate the 2D aspect ratio of a cell projected onto the XY plane.
    """
    # Create binary mask for this cell
    cell_mask = (instance_labels == cell_label)
    
    # Project onto XY plane (max projection along Z)
    xy_projection = np.max(cell_mask, axis=0).astype(np.uint8)
    
    if xy_projection.sum() < 10:  # Too few pixels
        return None
    
    # Get region properties
    labeled_projection = label(xy_projection)
    regions = regionprops(labeled_projection)
    
    if len(regions) == 0:
        return None
    
    # Take the largest region (in case of fragmentation)
    region = max(regions, key=lambda r: r.area)
    
    # Calculate aspect ratio
    major_axis = region.major_axis_length
    minor_axis = region.minor_axis_length
    
    if minor_axis == 0:
        return None
    
    return major_axis / minor_axis

# --- Analysis Function ---
def process_bacteria_instance_file(instance_file_path):
    """
    Loads a bacteria instance segmentation file, calculates the volume for each instance,
    optionally calculates aspect ratio, and returns a list of dictionaries.
    """
    print(f"  Processing file: {os.path.basename(instance_file_path)}")
    try:
        instance_labels = tifffile.imread(instance_file_path)
    except Exception as e:
        print(f"    Error reading file {instance_file_path}: {e}")
        return []

    unique_labels = np.unique(instance_labels)
    instance_labels_present = unique_labels[unique_labels != 0]

    if len(instance_labels_present) == 0:
        return []

    cell_metrics = []

    for cell_label in instance_labels_present:
        # Calculate the volume of the cell
        volume = np.sum(instance_labels == cell_label) * VOXEL_VOLUME
        
        metrics = {
            'Cell label': cell_label,
            'Volume': volume,
            'Aspect Ratio': np.nan
        }
        
        
        aspect = calculate_xy_aspect_ratio(instance_labels, cell_label)
        if aspect is not None:
            metrics['Aspect Ratio'] = aspect
        
        cell_metrics.append(metrics)
        
    return cell_metrics

# --- Main Aggregation Logic ---
def main():
    """
    Finds all bacteria instance files across all available time steps,
    aggregates metrics per cell, and saves the results to CSV files.
    """
    # Create output directory
    output_dir = str(REPO_ROOT / 'data' / 'derived' / 'microscopy' / 'cell_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Initialize list to store all data
    all_cell_data = []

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

            # Find all bacteria instance files for this sample
            all_instance_files = sorted(glob.glob(os.path.join(sample_dir, '*_bacteria_instances.tiff')))
            
            if not all_instance_files:
                print(f"    No '*_bacteria_instances.tiff' files found.")
                continue

            file_pattern = re.compile(r'sample_(\d+)_t(\d+)_bacteria_instances\.tiff')

            for instance_file in all_instance_files:
                file_match = file_pattern.search(os.path.basename(instance_file))
                
                if not file_match:
                    continue
                    
                time_step = int(file_match.group(2))
                
                cell_metrics = process_bacteria_instance_file(instance_file)
                
                # Add metadata to each cell's metrics
                for metric in cell_metrics:
                    metric.update({
                        'Dextran concentration': dextran_conc,
                        'Series': series_name,
                        'Time step': time_step
                    })
                    all_cell_data.append(metric)

    # Convert to DataFrame
    if not all_cell_data:
        print("\nNo cell data was processed. The CSV file will not be created.")
        return
        
    cells_df = pd.DataFrame(all_cell_data)
    
    # Reorder columns
    cells_df = cells_df[['Cell label', 'Volume', 'Aspect Ratio', 'Dextran concentration', 'Series', 'Time step']]
    
    # Save individual cell data to CSV
    output_path = os.path.join(output_dir, 'cell_metrics.csv')
    cells_df.to_csv(output_path, index=False)
    
    print(f"\nSaved cell metrics to {output_path}")
    
    # --- Summary statistics ---
    print("\n" + "="*60)
    print("CELL SIZE STATISTICS")
    print("="*60)
    
    summary_stats = []
    for dextran_conc in sorted(cells_df['Dextran concentration'].unique()):
        conc_data = cells_df[cells_df['Dextran concentration'] == dextran_conc]
        avg_volume = conc_data['Volume'].mean()
        std_volume = conc_data['Volume'].std()
        
        # Aspect ratio summary (only for rows where it was calculated)
        aspect_data = conc_data['Aspect Ratio'].dropna()
        avg_aspect = aspect_data.mean() if not aspect_data.empty else np.nan
        
        print(f"  - Dextran {dextran_conc}%: Vol={avg_volume:.3f}±{std_volume:.3f} µm³, Aspect={avg_aspect:.3f} (n={len(aspect_data)})")
        
        summary_stats.append({
            'Dextran concentration (%)': dextran_conc,
            'Number of cells': len(conc_data),
            'Average volume (µm³)': avg_volume,
            'Standard deviation (µm³)': std_volume,
            'Average Aspect Ratio': avg_aspect
        })
    
    summary_output_path = os.path.join(output_dir, 'cell_size_summary.csv')
    pd.DataFrame(summary_stats).to_csv(summary_output_path, index=False)
    print(f"\nSummary statistics saved to: {summary_output_path}")

if __name__ == "__main__":
    main()
