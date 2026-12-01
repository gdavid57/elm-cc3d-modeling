# BacteriaShapeBis reorientation demo

This is a minimal CompuCell3D demonstrator of the orientation realignment
used in Figure 6C of the paper. It requires a working CC3D 4.6 install with
the BacteriaShapeBis plugin (for example the `cellmatmod:cc3d4.6` image).

```bash
# from the repository root, with CC3D available
python examples/simulate_bacteria_reorientation_demo.py simulate --output-dir work/reorientation
python examples/simulate_bacteria_reorientation_demo.py render --input-dir work/reorientation --output-dir work/reorientation
```

Inside Docker:

```bash
docker run --rm -v "$PWD":/script_cc3d -w /script_cc3d cellmatmod:cc3d4.6 \
  conda run --no-capture-output -n cc3d_compile \
  python examples/simulate_bacteria_reorientation_demo.py simulate --output-dir work/reorientation
```

Outputs: `before.tiff`, `middle.tiff`, `after.tiff`, `orientation_timeseries.csv`,
and the corresponding PNG renders.
