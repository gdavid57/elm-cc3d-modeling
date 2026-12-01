# SPDX-License-Identifier: GPL-3.0-or-later
import os
import glob
import re
import numpy as np
import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGSHARE_HINT = (
    "Unpack the FigShare rheology CSVs into data/raw/rheology/ "
    "(DOI to come). See data/raw/README.md."
)

def analyze_lver(df, plateau_points=5, deviation=0.05):
    """
    Analyzes the LVER (Linear Viscoelastic Region) from storage modulus.
    Logic copied from interface.py
    """
    x = df['Shear Strain'].to_numpy()
    gp = df['Storage Modulus'].to_numpy()
    gl = df['Loss Modulus'].to_numpy()

    # Calculate plateau storage modulus
    plateau = np.nanmean(gp[:plateau_points])
    lower_bound = plateau * (1 - deviation)

    # Find the point where storage modulus drops below 95% of plateau
    idx_break = np.where(gp < lower_bound)[0]

    if idx_break.size and idx_break[0] > 0:
        i = idx_break[0]
        x1, y1_gp, y1_gl = x[i-1], gp[i-1], gl[i-1]
        x2, y2_gp, y2_gl = x[i],   gp[i],   gl[i]

        # Interpolate strain at lower_bound
        lver_strain = x1 + (lower_bound - y1_gp) * (x2 - x1) / (y2_gp - y1_gp)
        lver_storage = lower_bound

        # Interpolate loss modulus at lver_strain
        lver_loss = y1_gl + (lver_strain - x1) * (y2_gl - y1_gl) / (x2 - x1)
    else:
        # Fallback to last point if no break found
        lver_strain = x[-1]
        lver_storage = gp[-1]
        lver_loss = gl[-1]

    return {
        "Shear Strain (1)": lver_strain,
        "Storage Modulus (Pa)": lver_storage,
        "Loss Modulus (Pa)": lver_loss
    }

def main():
    raw_dir = str(REPO_ROOT / 'data' / 'raw' / 'rheology')
    output_dir = str(REPO_ROOT / 'data' / 'derived' / 'rheology')
    os.makedirs(output_dir, exist_ok=True)

    dextran_folders = sorted(glob.glob(os.path.join(raw_dir, "dextran_*")))
    if not dextran_folders:
        raise SystemExit(
            f"No raw rheology CSVs found under {raw_dir}.\n{FIGSHARE_HINT}"
        )

    for folder in dextran_folders:
        dextran_name = os.path.basename(folder)
        print(f"Processing {dextran_name} for LVER...")
        
        amplitude_files = sorted(glob.glob(os.path.join(folder, "*_AmplitudeSweep_*.csv")))
        
        if not amplitude_files:
            continue
            
        results = []
        for file_path in amplitude_files:
            # Extract sample name (e.g. S1 from dextran_0_AmplitudeSweep_S1.csv)
            match = re.search(r'_AmplitudeSweep_(S\d+)', os.path.basename(file_path))
            sample_name = match.group(1) if match else os.path.basename(file_path)
            
            # Read CSV skipping units row
            df = pd.read_csv(file_path, header=0, skiprows=[1])
            df = df.apply(pd.to_numeric, errors='coerce')
            
            lver_metrics = analyze_lver(df)
            lver_metrics['Sample'] = sample_name
            results.append(lver_metrics)
            
        if results:
            res_df = pd.DataFrame(results)
            # Reorder columns to match existing format: Sample, Shear Strain (1), Storage Modulus (Pa), Loss Modulus (Pa)
            res_df = res_df[['Sample', 'Shear Strain (1)', 'Storage Modulus (Pa)', 'Loss Modulus (Pa)']]
            
            output_file = os.path.join(output_dir, f"{dextran_name}_amplitude_sweep.csv")
            res_df.to_csv(output_file, index=False)
            print(f"  Saved {output_file}")

if __name__ == "__main__":
    main()

