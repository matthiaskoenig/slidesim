"""Write the map of the study channel: Zarr v3, zstd, float32 (rows = y, cols = x).

Run from the repository root:
    uvx --with 'zarr>=3.3' --with numpy python testdata/studies/channel/make_maps.py

The value is the coordinate x / 1000 (the position along the channel of
`testdata/meshes/channel.msh`, 0 at the inlet, 1 at the outlet), the direction map of the flow.
The raster covers [0, 1000] x [0, 40] um with a margin of 20 um.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

OUT = Path(__file__).resolve().parent
UM_PER_PX = 10.0
ORIGIN = [-20.0, -20.0]
ROWS, COLS = 9, 105


def position() -> np.ndarray:
    _, c = np.mgrid[0:ROWS, 0:COLS]
    x = ORIGIN[0] + c * UM_PER_PX
    return (x / 1000.0).astype(np.float32)


if __name__ == "__main__":
    path = OUT / "position.zarr"
    if path.exists():
        shutil.rmtree(path)
    arr = zarr.create_array(
        store=str(path),
        shape=(ROWS, COLS),
        chunks=(16, 128),
        dtype="float32",
        compressors=[ZstdCodec(level=3)],
        zarr_format=3,
    )
    arr[:] = position()
    print(
        json.dumps(
            {
                "id": "position",
                "path": "position.zarr",
                "um_per_px": UM_PER_PX,
                "origin_um": ORIGIN,
            }
        )
    )
