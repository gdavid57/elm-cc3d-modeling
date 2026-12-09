# Simulation configs

`published/lambda_shape_30/` is the parameter set of the published simulations
(lambda_shape = 30, thrust = 1e-12 N, 10 stochastic runs, 22200 MCS).

- 0 wt% dextran: V_ref = 1.2e6, omega = 1.7, L = 15, lattice 96^3, tau_M = 186.6 s
- 1 wt% dextran: V_ref = 1.9e6, omega = 0.9, L = 17, lattice 96^3, tau_M = 200.8 s
- 2 wt% dextran: V_ref = 6e7, omega = 0.5, L = 18, lattice 128^3, tau_M = 230.2 s

## Relaxation time of the transient branch (tau_M)

The relaxation time of the sliding (transient) reference of the Zener medium
(Eq. 7 of the paper) is the Maxwell time of the transient branch,
tau_M = eta_trans / G_trans (`published/lambda_shape_30/tau_values.json`).

In the configs it is still stored under the historical key `zener_tau_ret`.
The key is passed unchanged to the plugin:
`zener_tau_ret` (JSON) -> `<TauRet>` (CC3D XML, `model/simulate_gel_bacteria_system.py`)
-> `tau_ret` in `model/plugins/ZenerMedium/ZenerMediumPlugin.cpp`
(`theta_sliding` relaxes towards the current theta with `exp(-dt / tau_ret)`).
Renaming it would require rebuilding the plugin and the Docker image, so the
key name was kept; its value is tau_M.

The paper simulations are the tau_M re-run of December 2026 (10 seeds per
condition, Docker image `cellmatmod:cc3d4.6`, code at commit cd5e461).

`superseded/lambda_shape_30_tau_ret/` keeps the earlier configs, where
`zener_tau_ret` was the retardation time tau_ret = 312 / 433 / 625 s
(0 / 1 / 2 wt%). They are kept for reference only.

Experimental CSV paths in these files are relative to the repository root.
`model/batch_run.py` resolves them automatically.

Do not run a batch in-place inside `configs/`: copy the JSON into a working
directory (for example `work/dextran_0/`) so that `run_*` snapshots stay out
of the git tree (`work/` is gitignored).
