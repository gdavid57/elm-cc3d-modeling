# Simulation configs

`published/lambda_shape_30/` is the official confirmation set used in the paper
(lambda_shape = 30, thrust = 1e-12 N, 10 stochastic runs, 22200 MCS).

- 0 wt% dextran: V_ref = 1.2e6, omega = 1.7, L = 15, lattice 96^3
- 1 wt% dextran: V_ref = 1.9e6, omega = 0.9, L = 17, lattice 96^3
- 2 wt% dextran: V_ref = 6e7, omega = 0.5, L = 18, lattice 128^3

Experimental CSV paths in these files are relative to the repository root.
`model/batch_run.py` resolves them automatically.

Do not run a batch in-place inside `configs/`: copy the JSON into a working
directory (for example `work/dextran_0/`) so that `run_*` snapshots stay out
of the git tree (`work/` is gitignored).
