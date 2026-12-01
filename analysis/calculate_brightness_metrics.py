# SPDX-License-Identifier: GPL-3.0-or-later
import os
import glob
import re
import numpy as np
import tifffile
import pandas as pd
from pathlib import Path
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGSHARE_HINT = (
    "Unpack the FigShare confocal stacks into data/raw/microscopy/images/ "
    "(DOI to come). See data/raw/README.md."
)

def calculate_cnr(convolved_path, mask_path):
    """
    Calculates the mean signal intensity, mean background intensity,
    standard deviation of background, and the Contrast-to-Noise Ratio (CNR)
    using the mask.
    CNR = (Mean Signal - Mean Background) / Std Dev Background
    
    Args:
        convolved_path: Path to the convolved image (signal values)
        mask_path: Path to the mask image (binary classification)
        
    Returns:
        tuple: (mean_signal, mean_background, std_background, cnr)
    """
    try:
        image = tifffile.imread(convolved_path)
        mask = tifffile.imread(mask_path)
        
        # Ensure they have the same shape
        if image.shape != mask.shape:
            print(f"Warning: Shape mismatch between {convolved_path} and {mask_path}")
            return np.nan, np.nan, np.nan, np.nan

        # Signal is where mask > 0, Background is where mask == 0
        signal_pixels = image[mask > 0]
        background_pixels = image[mask == 0]
        
        if len(signal_pixels) == 0 or len(background_pixels) == 0:
            return np.nan, np.nan, np.nan, np.nan
            
        mean_signal = np.mean(signal_pixels)
        mean_background = np.mean(background_pixels)
        std_background = np.std(background_pixels)
        
        # CNR formula
        if std_background > 0:
            cnr = (mean_signal - mean_background) / std_background
        else:
            cnr = np.nan
        
        return mean_signal, mean_background, std_background, cnr
        
    except Exception as e:
        print(f"Error processing pair {os.path.basename(convolved_path)}: {e}")
        return np.nan, np.nan, np.nan, np.nan

def main():
    # Create output directory
    output_dir = str(REPO_ROOT / 'data' / 'derived' / 'microscopy' / 'brightness_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Initialize list to store data
    brightness_data = []

    # Find all dextran directories
    root_dir = str(REPO_ROOT / 'data' / 'raw' / 'microscopy' / 'images')
    found_dextran_dirs = sorted(glob.glob(os.path.join(root_dir, 'dextran_*')))
    if not found_dextran_dirs:
        raise SystemExit(
            f"No microscopy images found under {root_dir}.\n{FIGSHARE_HINT}"
        )

    for dextran_dir in found_dextran_dirs:
        dextran_name = os.path.basename(dextran_dir)
        dextran_match = re.search(r'dextran_(\d+)', dextran_name)
        dextran_conc = float(dextran_match.group(1)) if dextran_match else np.nan
        
        print(f"\nProcessing Condition: {dextran_name} (Conc: {dextran_conc}%)")

        # Find all sample directories
        sample_dirs = sorted(glob.glob(os.path.join(dextran_dir, 'sample_*')))
        
        for sample_dir in sample_dirs:
            series_name = os.path.basename(sample_dir)
            
            # Find all convolved files
            convolved_files = sorted(glob.glob(os.path.join(sample_dir, '*_convolved.tiff')))
            
            for conv_file in tqdm(convolved_files, desc=f"  Analyzing {series_name}"):
                # Construct mask path
                mask_file = conv_file.replace('_convolved.tiff', '_mask.tiff')
                
                if not os.path.exists(mask_file):
                    continue
                
                # Extract time step from filename (e.g., sample_1_t00_convolved.tiff)
                time_match = re.search(r'_t(\d+)_', os.path.basename(conv_file))
                time_step = int(time_match.group(1)) if time_match else np.nan
                
                mean_sig, mean_bg, std_bg, cnr = calculate_cnr(conv_file, mask_file)
                
                brightness_data.append({
                    'Dextran concentration': dextran_conc,
                    'Series': series_name,
                    'Time step': time_step,
                    'Mean Signal': mean_sig,
                    'Mean Background': mean_bg,
                    'Std Background': std_bg,
                    'CNR': cnr
                })

    if not brightness_data:
        print("No brightness data processed.")
        return

    # Convert to DataFrame and save
    df = pd.DataFrame(brightness_data)
    output_path = os.path.join(output_dir, 'brightness_metrics.csv')
    df.to_csv(output_path, index=False)
    
    print(f"\nSaved brightness metrics to {output_path}")

    # Display some summary stats
    print("\nSummary CNR by Dextran concentration:")
    summary = df.groupby('Dextran concentration')['CNR'].agg(['mean', 'std', 'count'])
    print(summary)

if __name__ == "__main__":
    main()

