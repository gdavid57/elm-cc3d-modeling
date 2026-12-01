# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path
from cc3d.core.developer_zone.developer_zone_config import configure_developer_zone  # pyright: ignore[reportMissingImports]

configure_developer_zone(
    Path("/src-cc3d/CompuCell3D"), Path("/src-cc3d/CompuCell3D_dev_zone_build")
)
