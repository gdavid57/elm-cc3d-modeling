# SPDX-License-Identifier: GPL-3.0-or-later
import os
import glob
import re
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit

# --- Rheological Models (copied from interface.py) ---

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGSHARE_HINT = (
    "Unpack the FigShare rheology CSVs into data/raw/rheology/ "
    "(DOI to come). See data/raw/README.md."
)

def burgers_model_creep_recovery(t_data, G1, eta1, G2, eta2, sigma0_val, t_release_val):
    G1, eta1, G2, eta2 = [max(v, 1e-9) for v in [G1, eta1, G2, eta2]]
    tau2 = eta2 / G2
    def J(t):
        return (1/G1) + (t/eta1) + (1/G2) * (1 - np.exp(-t/tau2))
    creep_term = sigma0_val * J(t_data)
    recovery_term = np.zeros_like(t_data)
    mask = t_data > t_release_val
    if np.any(mask):
        t_after_release = t_data[mask] - t_release_val
        recovery_term[mask] = sigma0_val * J(t_after_release)
    return creep_term - recovery_term

def maxwell_model_creep_recovery(t_data, G, eta, sigma0_val, t_release_val):
    G, eta = [max(v, 1e-9) for v in [G, eta]]
    def J(t): return (1/G) + (t/eta)
    creep_term = sigma0_val * J(t_data)
    recovery_term = np.zeros_like(t_data)
    mask = t_data > t_release_val
    if np.any(mask):
        t_after_release = t_data[mask] - t_release_val
        recovery_term[mask] = sigma0_val * J(t_after_release)
    return creep_term - recovery_term

def kelvin_voigt_model_creep_recovery(t_data, G, eta, sigma0_val, t_release_val):
    G, eta = [max(v, 1e-9) for v in [G, eta]]
    tau = eta / G
    def J(t): return (1/G) * (1 - np.exp(-t/tau))
    creep_term = sigma0_val * J(t_data)
    recovery_term = np.zeros_like(t_data)
    mask = t_data > t_release_val
    if np.any(mask):
        t_after_release = t_data[mask] - t_release_val
        recovery_term[mask] = sigma0_val * J(t_after_release)
    return creep_term - recovery_term

def zener_model_creep_recovery(t_data, G_perm, G_trans, eta_trans, sigma0_val, t_release_val):
    G_perm, G_trans, eta_trans = [max(v, 1e-9) for v in [G_perm, G_trans, eta_trans]]
    tau_ret = eta_trans * (G_perm + G_trans) / (G_perm * G_trans)
    def J(t):
        term_eq = 1.0 / G_perm
        term_trans = (1.0 / G_perm) - (1.0 / (G_perm + G_trans))
        return term_eq - term_trans * np.exp(-t / tau_ret)
    creep_term = sigma0_val * J(t_data)
    recovery_term = np.zeros_like(t_data)
    mask = t_data > t_release_val
    if np.any(mask):
        t_after_release = t_data[mask] - t_release_val
        recovery_term[mask] = sigma0_val * J(t_after_release)
    return creep_term - recovery_term

def calculate_r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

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
        print(f"Processing {dextran_name} for Rheological Fitting...")
        
        creep_files = sorted(glob.glob(os.path.join(folder, "*_CreepRecovery_*.csv")))
        if not creep_files: continue
            
        all_results = []
        for file_path in creep_files:
            match = re.search(r'_CreepRecovery_(S\d+_\d+Pa)', os.path.basename(file_path))
            sample_name = match.group(1) if match else os.path.basename(file_path)
            
            # Extract sigma0 from sample name (e.g. S1_50Pa -> 50)
            sigma0_val = float(sample_name.split("_")[-1][:-2])
            
            df = pd.read_csv(file_path, header=0, skiprows=[1])
            df = df.apply(pd.to_numeric, errors='coerce').dropna(subset=['Time', 'Shear Strain'])
            
            t_exp = df["Time"].values
            # interface.py divides strain by 100 if it was in % (the raw data shows [%])
            strain_exp = df["Shear Strain"].values / 100.0 
            
            # Find t_release: first time where stress drops near zero
            stress = df["Shear Stress"].values
            idx_release = np.where(stress < 1.0)[0][0] if np.any(stress < 1.0) else None
            t_release_val = t_exp[idx_release] if idx_release is not None else 300.0
            
            # --- Artifact Pruning (Specific requested ranges) ---
            # Remove points until 1.83s and points from t_release until 309.626s
            mask_keep = ~((t_exp < 1.84) | ((t_exp >= t_release_val) & (t_exp <= 309.627)))
            t_fit = t_exp[mask_keep]
            strain_fit = strain_exp[mask_keep]

            res = {"Sample": sample_name}
            
            # --- Fitting Models ---
            # Burgers
            try:
                p_burgers, _ = curve_fit(lambda t, G1, e1, G2, e2: burgers_model_creep_recovery(t, G1, e1, G2, e2, sigma0_val, t_release_val), 
                                         t_fit, strain_fit, p0=[10000, 1e8, 10000, 1e6], bounds=(0, np.inf), maxfev=10000)
                res.update({f"burgers_{k}": v for k, v in zip(["G1 (Pa)", "η1 (Pa·s)", "G2 (Pa)", "η2 (Pa·s)"], p_burgers)})
                res["burgers_R2 Score"] = calculate_r2_score(strain_fit, burgers_model_creep_recovery(t_fit, *p_burgers, sigma0_val, t_release_val))
            except: pass

            # Maxwell
            try:
                p_maxwell, _ = curve_fit(lambda t, G, e: maxwell_model_creep_recovery(t, G, e, sigma0_val, t_release_val), 
                                         t_fit, strain_fit, p0=[10000, 1e8], bounds=(0, np.inf), maxfev=5000)
                res.update({f"maxwell_{k}": v for k, v in zip(["G (Pa)", "η (Pa·s)"], p_maxwell)})
                res["maxwell_R2 Score"] = calculate_r2_score(strain_fit, maxwell_model_creep_recovery(t_fit, *p_maxwell, sigma0_val, t_release_val))
            except: pass

            # Kelvin
            try:
                p_kelvin, _ = curve_fit(lambda t, G, e: kelvin_voigt_model_creep_recovery(t, G, e, sigma0_val, t_release_val), 
                                        t_fit, strain_fit, p0=[10000, 1e6], bounds=(0, np.inf), maxfev=5000)
                res.update({f"kelvin_{k}": v for k, v in zip(["G (Pa)", "η (Pa·s)"], p_kelvin)})
                res["kelvin_R2 Score"] = calculate_r2_score(strain_fit, kelvin_voigt_model_creep_recovery(t_fit, *p_kelvin, sigma0_val, t_release_val))
            except: pass

            # Zener
            try:
                p_zener, _ = curve_fit(lambda t, Gp, Gt, et: zener_model_creep_recovery(t, Gp, Gt, et, sigma0_val, t_release_val), 
                                       t_fit, strain_fit, p0=[10000, 10000, 1e6], bounds=(0, np.inf), maxfev=10000)
                res["zener_G1 (Pa)"] = p_zener[0]
                res["zener_G2 (Pa)"] = p_zener[1]
                res["zener_η2 (Pa·s)"] = p_zener[2]
                res["zener_R2 Score"] = calculate_r2_score(strain_fit, zener_model_creep_recovery(t_fit, *p_zener, sigma0_val, t_release_val))
            except: pass
            
            all_results.append(res)
            
        if all_results:
            df_out = pd.DataFrame(all_results)
            # Reorder columns to match existing format
            cols = ["Sample", "burgers_G1 (Pa)", "burgers_η1 (Pa·s)", "burgers_G2 (Pa)", "burgers_η2 (Pa·s)", "burgers_R2 Score",
                    "maxwell_G (Pa)", "maxwell_η (Pa·s)", "maxwell_R2 Score",
                    "kelvin_G (Pa)", "kelvin_η (Pa·s)", "kelvin_R2 Score",
                    "zener_G1 (Pa)", "zener_G2 (Pa)", "zener_η2 (Pa·s)", "zener_R2 Score"]
            df_out = df_out.reindex(columns=cols)
            output_file = os.path.join(output_dir, f"{dextran_name}_creep_recovery.csv")
            df_out.to_csv(output_file, index=False)
            print(f"  Saved {output_file}")

if __name__ == "__main__":
    main()

