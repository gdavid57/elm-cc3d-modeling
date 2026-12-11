# elm-cc3d-modeling

| 0 wt% dextran | 1 wt% dextran | 2 wt% dextran |
|:---:|:---:|:---:|
| ![0 wt% dextran](docs/media/colony_gel_dextran_0.gif) | ![1 wt% dextran](docs/media/colony_gel_dextran_1.gif) | ![2 wt% dextran](docs/media/colony_gel_dextran_2.gif) |

*One simulation per dextran condition with the published parameters (22 200 MCS, 1 MCS = 1 s). Opaque rods are bacteria; the translucent outline marks the neighbouring gel interface.*

CompuCell3D (Cellular Potts) model of confined bacterial growth in
LB-agarose-dextran gels, accompanying the paper:

**Modelling cell growth under mechanical constraints**
Gabriel David, Jagjot Arora, Thierry Bonnabaud La Bruyère, Shrikrishnan Sankaran, Rafael Libanori and Adélaïde Raguin.

This repository contains the simulation code, the custom CC3D 4.6 plugins,
the published configs, analysis and figure scripts, and the small derived
tables needed to rerun the model and the quantitative plots. Raw microscopy
images, raw rheology curves, and full simulation snapshots are not included
here. They are available from a
[Google Drive folder](https://drive.google.com/drive/folders/1uVw_Hlt-wE9pG9PMwp_hWaPqfem6Oe6w?usp=sharing) (three zip archives, each with its README and
file list). FigShare, where the data will be deposited with a DOI, is
currently under maintenance; the Drive folder is a temporary mirror until
the FigShare record is online.

## Model in brief

Engineered living materials are represented as *E. coli* growing in a
viscoelastic gel at 0, 1 and 2 wt% dextran. The implementation uses
CompuCell3D 4.6.0.1 with two custom C++ plugins:

- **BacteriaShapeBis** -- spherocylindrical shape constraint, elongation and
  division of rod-shaped cells, plus a small propulsive thrust.
- **ZenerMedium** -- Zener (standard linear solid) viscoelastic response of
  the surrounding gel. The reference volume $V_{\mathrm{ref}}$ and the
  rheological moduli taken from creep-recovery fits control how strongly
  the medium resists colony expansion.

Time mapping: 1 MCS = 1 s. The published simulations last 22 200 MCS
(snapshots every 1 800 MCS) and are repeated 10 times with different random
seeds. Shared parameters are $\lambda_{\mathrm{shape}} = 30$ and a thrust of
$10^{-12}$ N (1 pN). The relaxation time of the transient branch is the
Maxwell time $\tau_M = \eta_{\mathrm{trans}}/G_{\mathrm{trans}}$ = 186.6 / 200.8 /
230.2 s for 0 / 1 / 2 wt% dextran (config key `zener_tau_ret`, see
`configs/README.md`). Condition-specific values are:

| Dextran | omega | L (voxels) | V_ref (voxels) | lattice |
|---------|-------|------------|----------------|---------|
| 0 wt%   | 1.7   | 15         | 1.2e6          | 96^3    |
| 1 wt%   | 0.9   | 17         | 1.9e6          | 96^3    |
| 2 wt%   | 0.5   | 18         | 6e7            | 128^3   |

The animations at the top of this page show one published-parameter simulation per condition.
To regenerate them, write working configs with a denser snapshot interval,
run one simulation per condition, then render:

```bash
python figures/make_readme_gifs.py --prepare-configs
# run the three simulations (see the script's docstring), then:
PYVISTA_OFF_SCREEN=1 python figures/make_readme_gifs.py --render
```

## Repository layout

```
model/          Simulation entry points and published plugin sources
configs/        Official default_config.json files (lambda_shape = 30)
docker/         Dockerfile for the cellmatmod:cc3d4.6 image and launch scripts
analysis/       Microscopy, solidity, distance and rheology analysis
figures/        Scripts that regenerate the paper and SI figures, plus README GIFs
docs/media/     Animated 3D renders of colony-gel evolution (README)
environment/    Conda environment files
data/derived/   Small aggregated CSVs tracked in git
data/raw/       Placeholders for the FigShare archive (gitignored)
examples/       BacteriaShapeBis reorientation demo (Figure 6C)
```

## Installation

### Option A -- Docker (recommended to run simulations)

```bash
docker/build_image.sh
# equivalent to: docker build -t cellmatmod:cc3d4.6 docker/
```

The image builds CompuCell3D 4.6.0.1 from source and compiles the custom
Developer Zone plugins. The build context is the `docker/` directory; no
host-specific paths are required.

### Option B -- Analysis and figures only

```bash
conda env create -f environment/analysis.yml
conda activate elm-cc3d-analysis
```

With the Anaconda Miniconda installer, conda may first ask you to accept
the Terms of Service of its default channels (`conda tos accept ...`);
Miniforge or micromamba avoid this, since the environment only uses
conda-forge.

**Headless Linux machines.** Figures 7, S2C-S4C, S2D-S4D, the Figure 6C
render and the README GIFs use off-screen PyVista/VTK rendering, which
needs an OpenGL implementation. On a server without a display or GPU, install Mesa in the
environment and select its surfaceless EGL backend before running them:

```bash
conda install -n elm-cc3d-analysis -c conda-forge mesalib
export EGL_PLATFORM=surfaceless
export __EGL_VENDOR_LIBRARY_DIRS="$CONDA_PREFIX/share/glvnd/egl_vendor.d"
```

The full compile environment used to build the image is
`environment/environment.yml` (copied from `docker/environment.yaml`).

## How to run a published simulation

Copy a config into a working directory so that snapshot output is not
written inside `configs/`:

```bash
mkdir -p work/dextran_0
cp configs/published/lambda_shape_30/dextran_0/default_config.json work/dextran_0/
docker/run_simulation.sh work/dextran_0/default_config.json 10 2
```

This launches 10 runs with 2 container-side jobs via `model/batch_run.py`.
Each run is seeded with its run index. Aggregated CSVs are written next to
the copied config (`metrics_time_series_mean.csv`,
`distance_distributions_mean.csv`, and related files).

To plot a new batch run against the experimental data, add `--plot` to the
`batch_run.py` command, or run
`python figures/generate_simulation_sm_plots.py work/dextran_0/default_config.json`
afterwards. When the config sits next to its own aggregated CSVs, the plots
are written to `work/dextran_0/figures/`; with a published config they use
the tracked results and go to `figures/output/si/`.

Without Docker, from an environment where the custom CC3D plugins are
installed:

```bash
python model/batch_run.py work/dextran_0/default_config.json -n 10 -j 2 --single-thread-libs
```

A single run:

```bash
python model/simulate_gel_bacteria_system.py work/dextran_0/default_config.json
```

The simulation reads the derived microscopy CSVs under
`data/derived/microscopy/` (already in this repository) to follow the
observed colony volume trajectory. It does not need the raw image stacks.

## Where figures are written

All generated figures go under `figures/output/` (this directory is
gitignored). Scripts create the following subfolders:

- `figures/output/rheology/` -- Figures 1 and 2, Figure S2, plus intermediate rheology panels
- `figures/output/microscopy/` -- Figures 3, 4 and 5, and SI mosaics S2C/S3C/S4C
- `figures/output/simulations/` -- Figures 7 and 8
- `figures/output/si/` -- SI simulation panels (S2D--S4F) and assembled copies

`figures/build_publication_figures.py` also copies the paper-ready files to
`figures/output/paper/Figure{1-5,7,8}.pdf` and `figures/output/paper/si/` (including `FigureS2.pdf`).

### Figure regeneration table

| Figure | Script | Required data | Output |
|--------|--------|---------------|--------|
| Figure 1 (rheology data) | `python figures/generate_rheology_plots.py` | `data/derived/rheology/` (in git) | `figures/output/rheology/figure1_main.pdf` (and `.png`) |
| Figure 2 (Zener fits) | same | `data/derived/rheology/` (in git) | `figures/output/rheology/figure2_main.pdf` |
| Figure 3 (microscopy images + CNR) | `python figures/generate_microscopy_plots.py` | derived metrics in `data/derived/microscopy/` **and** raw stacks in `data/raw/microscopy/images/` (FigShare) | `figures/output/microscopy/figure3_main.pdf` |
| Figure 4 (cell-level analysis) | same | `data/derived/microscopy/` only | `figures/output/microscopy/figure4_main.pdf` |
| Figure 5 (colony-level analysis) | same | `data/derived/microscopy/` only | `figures/output/microscopy/figure5_main.pdf` |
| Figure 6 (plugin geometry) | panels A, B and D are schematics, not generated here; panel C: `python examples/simulate_bacteria_reorientation_demo.py simulate --output-dir work/reorientation`, then `... render --input-dir work/reorientation` (see `examples/README.md`) | a working CC3D install with BacteriaShapeBis (simulate); analysis env (render) | `work/reorientation/`: `before/middle/after.tiff`, then `.png` after `render` |
| Figure 7 (3D exp vs sim) | `python figures/generate_simulation_figures.py --only 7` | raw images in `data/raw/microscopy/images/` **and** official snapshots in `data/derived/simulations/dextran_{0,1,2}/run_*/snapshots/` (FigShare); configs in `configs/published/` | `figures/output/simulations/Figure7.pdf` |
| Figure 8 (solidity and distances) | `python figures/generate_simulation_figures.py --only 8` | `data/derived/simulations/` and `data/derived/microscopy/` (in git) plus published configs | `figures/output/simulations/Figure8.pdf` |
| Figure S1 (creep-recovery schematic) | not generated by a script in this repository | -- | -- |
| Figure S2 (strain regime of the creep experiments: stress-strain curves, creep strain at 50 Pa, G' vs strain with LVR limits) | `python figures/generate_rheology_sm_plots.py` | `data/derived/rheology/` (in git; curve extracts in `data/derived/rheology/curves/`, regenerable from the raw CSVs with `python analysis/extract_rheology_curves.py`) | `figures/output/rheology/FigureS2.pdf` (and `.png`) |
| Figures S2A, S3A, S4A (per-sample creep fits) and S2B, S3B, S4B (amplitude sweeps) | `figures/build_publication_figures.py` assembles them from intermediate PNGs (`dextran_*_S1.png`, `dextran_*_lver_plot.png`) | those PNGs are not produced by the current fitting scripts and are not in git; they can be placed in `figures/output/rheology/` if you have them | `figures/output/paper/si/FigureS2A.pdf` (etc.) |
| Figures S2C, S3C, S4C (experimental 3D groups) | `python figures/generate_microscopy_sm_plots.py` | raw stacks in `data/raw/microscopy/images/` (FigShare) | `figures/output/microscopy/FigureS2C.pdf` (etc.) |
| Figures S2D, S3D, S4D (simulated 3D renders) | `python figures/generate_simulation_sm_plots.py configs/published/lambda_shape_30/dextran_N/default_config.json` | official snapshots in `data/derived/simulations/dextran_N/run_*/` (FigShare) | `figures/output/si/dextran_N/final_3d_renders_combined.pdf` |
| Figures S2E, S3E, S4E (per-run solidity) and S2F, S3F, S4F (per-run distances) | same, with `--no-3d` if snapshots are not available | aggregated CSVs in `data/derived/simulations/dextran_N/` (in git) | `figures/output/si/dextran_N/solidity_per_run.pdf` and `distance_distribution_per_run.pdf` |

Figure 7 uses one common scale for all three dextran columns, in both the experimental row (A) and the simulation row (B), with a single 5 µm scale bar. The former per-column scales can be restored with `--per-column-scale`.

Running `python figures/generate_microscopy_plots.py` without arguments builds
Figures 4 and 5 first (derived data only), then Figure 3. If the raw images
are missing, Figures 4 and 5 are still written and the script exits with a
clear error for Figure 3.

Running `python figures/generate_simulation_figures.py` without arguments
builds Figure 8 first, then Figure 7, with the same behaviour if snapshots
or raw images are missing.

To refit rheology tables from the raw curves, unpack the FigShare rheology
files into `data/raw/rheology/` and run
`python analysis/calculate_rheological_fitting.py` (and
`python analysis/calculate_lver_moduli.py` for the amplitude-sweep table).
The microscopy metric scripts under `analysis/` likewise read
`data/raw/microscopy/images/` and write `data/derived/microscopy/`.

## Where to find the data

- **This repository:** derived microscopy metrics, rheology fit tables, and
  aggregated official simulation CSVs (except the large
  `approximation_time_series_all.csv` files).
- **[Google Drive folder](https://drive.google.com/drive/folders/1uVw_Hlt-wE9pG9PMwp_hWaPqfem6Oe6w?usp=sharing):** raw confocal images, raw rheology CSVs,
  and the published simulation outputs (`microscopy_raw`, `rheology_raw`,
  `simulations_published`). This is a temporary mirror while FigShare is
  under maintenance; the archives will be deposited on FigShare with a DOI
  as soon as it is back online. References to "FigShare" below refer to
  these same archives.

See `data/raw/README.md` for the unpack layout.

## License

This project is licensed under the GNU General Public License v3.0 or later.
See `LICENSE` for the full official text.

Parts derived from CompuCell3D remain under the MIT License of CompuCell3D
(Copyright (c) 2022 Biocomplexity Institute). In particular the standard
Developer Zone plugins, build files and Python wrappers under
`docker/DeveloperZone/` are MIT-licensed; they are listed, with the MIT
license text, in `NOTICE`. Do not attach a GPL SPDX header to those files.
