# SPDX-License-Identifier: GPL-3.0-or-later
"""
Extract the compact rheology curves used by Figure S2 from the raw
Anton Paar exports (Batch 2).

Raw files are read, never modified. They are expected under
``data/raw/rheology/`` (FigShare layout) or in any folder passed with
``--raw-dir`` (for example the original ``Batch2`` export folder, with one
``Agarose_2_Dextran_N/`` sub-folder per dextran concentration). Files are
found by name, whatever the folder depth:

  *Dextran_N_AmplitudeSweep_S*.csv            -> amplitude-sweep curves
  *Dextran_N_StressStrain_S*.csv              -> stress-strain curves
  *Dextran_N_CreepRecovery_S*_50Pa*.csv       -> creep at 50 Pa

Output (``data/derived/rheology/curves/``, tracked in git, long format,
one file per quantity and dextran concentration, strains as pure numbers):
  dextran_N_amplitude_sweep_curves.csv   Sample, Shear Strain (1), Shear Stress (Pa),
                                         Storage Modulus (Pa), Loss Modulus (Pa)
  dextran_N_stress_strain_curves.csv     Sample, Shear Rate (1/s), Shear Strain (1),
                                         Shear Stress (Pa)
  dextran_N_creep_50Pa_curves.csv        Sample, Original_sample, Time (s),
                                         Shear Strain (1), Shear Stress (Pa)

Selection (same samples as the creep fits in data/derived/rheology):
  * amplitude sweeps: all samples (S1-S3);
  * stress-strain: first loading ramp only (a second block appended by the
    rheometer in one 2 wt% file is ignored), sorted by strain and cut at the
    stress maximum; the 0 wt% ramps run at a lower shear rate (~0.002 1/s,
    the others ~0.01 1/s), which is kept in the 'Shear Rate (1/s)' column;
  * creep at 50 Pa: 0 and 1 wt%: S1-S3; 2 wt%: S2-S4 of the original export
    (labelled S1-S3 in the creep fits, 'Original_sample' keeps the original
    name). S1 (10 Pa) and S5 (softest sample, not used in the fits) are skipped.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = REPO_ROOT / "data" / "raw" / "rheology"
DEFAULT_OUT = REPO_ROOT / "data" / "derived" / "rheology" / "curves"
DEXTRANS = (0, 1, 2)


def _find(raw_dir: Path, dex: int, test: str) -> list[Path]:
    pat = re.compile(rf"dextran_{dex}_{test}_", re.IGNORECASE)
    return sorted(p for p in raw_dir.rglob("*.csv") if pat.search(p.name))


def _blocks(path: Path) -> list[pd.DataFrame]:
    """Split an Anton Paar export into its data blocks (header + units rows)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out, header, rows = [], None, []
    for line in lines:
        fields = line.split(",")
        if fields[0].startswith("Point No."):
            if header is not None:
                out.append(pd.DataFrame(rows, columns=header))
            header, rows = [f.strip() for f in fields], []
        elif header is not None and fields[0].strip().isdigit():
            rows.append(fields[: len(header)])
    if header is not None:
        out.append(pd.DataFrame(rows, columns=header))
    return [b.apply(pd.to_numeric, errors="coerce") for b in out]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    print(f"  {path.relative_to(REPO_ROOT)}  ({len(df)} rows, {path.stat().st_size / 1024:.0f} kB)")


def extract_amplitude(raw_dir: Path, dex: int) -> pd.DataFrame:
    frames = []
    for p in _find(raw_dir, dex, "AmplitudeSweep"):
        sample = re.search(r"_AmplitudeSweep_(S\d+)", p.name).group(1)
        d = pd.read_csv(p, header=0, skiprows=[1]).apply(pd.to_numeric, errors="coerce")
        d = d[["Shear Strain", "Shear Stress", "Storage Modulus", "Loss Modulus"]].dropna()
        d.columns = ["Shear Strain (1)", "Shear Stress (Pa)", "Storage Modulus (Pa)", "Loss Modulus (Pa)"]
        d.insert(0, "Sample", sample)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def extract_stress_strain(raw_dir: Path, dex: int) -> pd.DataFrame:
    frames = []
    for p in _find(raw_dir, dex, "StressStrain"):
        sample = re.search(r"_StressStrain_(S\d+)", p.name).group(1)
        d = _blocks(p)[0][["Shear Rate", "Shear Strain", "Shear Stress"]].dropna()
        d = d.sort_values("Shear Strain", kind="stable").reset_index(drop=True)
        d = d.iloc[: int(np.argmax(d["Shear Stress"].to_numpy())) + 1].copy()
        d["Shear Strain"] = d["Shear Strain"] / 100.0  # [%] in the export
        d.columns = ["Shear Rate (1/s)", "Shear Strain (1)", "Shear Stress (Pa)"]
        d.insert(0, "Sample", sample)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def extract_creep(raw_dir: Path, dex: int) -> pd.DataFrame:
    frames = []
    for p in _find(raw_dir, dex, "CreepRecovery"):
        m = re.search(r"_CreepRecovery_S(\d+)([_-])50Pa", p.name)
        if not m:
            continue  # ascending-stress series, 10 Pa runs, ...
        n, hyphen = int(m.group(1)), m.group(2) == "-"
        if dex == 2 and hyphen:  # original export: S2-S4 are the retained replicates
            if n not in (2, 3, 4):
                continue
            label = f"S{n - 1}_50Pa"
        else:
            if n not in (1, 2, 3):
                continue
            label = f"S{n}_50Pa"
        d = pd.read_csv(p, header=0, skiprows=[1]).apply(pd.to_numeric, errors="coerce")
        d = d[["Time", "Shear Strain", "Shear Stress"]].dropna()
        d["Shear Strain"] = d["Shear Strain"] / 100.0  # [%] in the export
        d.columns = ["Time (s)", "Shear Strain (1)", "Shear Stress (Pa)"]
        d.insert(0, "Original_sample", f"S{n}")
        d.insert(0, "Sample", label)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if not args.raw_dir.exists():
        raise SystemExit(
            f"No raw rheology folder at {args.raw_dir}.\n"
            "Unpack the FigShare rheology CSVs into data/raw/rheology/ (DOI to come) "
            "or pass --raw-dir. See data/raw/README.md."
        )
    for dex in DEXTRANS:
        print(f"Dextran {dex} wt%")
        for name, fn in (
            ("amplitude_sweep", extract_amplitude),
            ("stress_strain", extract_stress_strain),
            ("creep_50Pa", extract_creep),
        ):
            df = fn(args.raw_dir, dex)
            if df.empty:
                print(f"  [WARN] no {name} files found for dextran {dex}")
                continue
            _write(df, args.out_dir / f"dextran_{dex}_{name}_curves.csv")


if __name__ == "__main__":
    main()
