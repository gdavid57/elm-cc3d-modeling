# Raw data (not in git)

Place the FigShare archive here once the DOI is available (DOI to come).

Suggested layout:

```
data/raw/microscopy/images/dextran_{0,1,2}/   # confocal stacks used in Figures 3-5 and 7
data/raw/rheology/dextran_{0,1,2}/            # raw creep-recovery, amplitude-sweep and stress-strain CSVs
```

Official CompuCell3D snapshots (10 runs per condition) can be unpacked into:

```
data/derived/simulations/dextran_{0,1,2}/run_*/
```

so that they sit next to the aggregated CSV files already tracked in git.
Those snapshot folders are gitignored.
