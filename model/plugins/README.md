# Published CompuCell3D plugins

This folder contains the two custom plugins used in the paper:

- `BacteriaShapeBis` -- elongation, division and shape constraint of rod-shaped cells
- `ZenerMedium` -- Zener (standard linear solid) viscoelastic medium

The Docker image is built from `docker/DeveloperZone/`, which also includes
stock CompuCell3D Developer Zone helper plugins (for example SimpleVolume,
VolumeMean and GrowthSteppable) required by the existing `pyinterface` wrapper.
Those helpers are not part of the published model itself.
