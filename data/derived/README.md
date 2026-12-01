# Derived data included in this repository

These files are **not** raw experimental measurements. They are small
aggregated tables needed to run the published simulations and to
regenerate quantitative figures.

- `microscopy/` -- colony and cell metrics (solidity, volume, distances, brightness)
  computed from the confocal stacks. The simulations read the group and cell
  CSVs at runtime to set the observed volume trajectory used by the Zener
  medium. These values are derived experimental results.
- `rheology/` -- Burgers / Zener fit tables used to plot Figure 2. Raw
  creep-recovery curves belong on FigShare (`data/raw/rheology/`).
- `simulations/dextran_{0,1,2}/` -- aggregated metrics from the 10 official
  confirmation runs (lambda_shape = 30). Per-run snapshot stacks are not
  included; unpack them from FigShare into the same folders if you need
  Figures 7-8 renderings or want to re-aggregate the results.

The large per-run tables `approximation_time_series_all.csv` (about 15 MB
each) are omitted here and should travel with the FigShare simulation archive.
