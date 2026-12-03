"""Native multispectral SpaceNet 2 alignment used for evaluation."""
import numpy as np
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import reproject
FINE=128
COARSE=32
N_TILES_PER_SIDE=5
TILE_COUNT=25
WINDOW_OFFSET=4

def decode_scene(row, blob, base_offset):
    ms_offset = int(row.offset_ms) - base_offset
    ms_bytes = blob[ms_offset:ms_offset + int(row.size_ms)]
    label_offset = int(row.offset_buildings) - base_offset
    label_bytes = blob[label_offset:label_offset + int(row.size_buildings)]
    with MemoryFile(ms_bytes) as ms_mem, MemoryFile(label_bytes) as label_mem:
        with ms_mem.open() as ms, label_mem.open() as labels:
            if ms.count != 8 or abs(ms.width - 162.5) > 1 or abs(ms.height - 162.5) > 1:
                raise ValueError(f'Unexpected multispectral raster geometry for sample {row.sample_id}')
            if labels.count != 1 or labels.width != 650 or labels.height != 650:
                raise ValueError(f'Unexpected label raster geometry for sample {row.sample_id}')
            yall = labels.read(1)
            if not np.isin(np.unique(yall), [0, 1]).all():
                raise ValueError(f'Unexpected binary label values: {np.unique(yall)[:8]}')
            if int(ms.read().max()) > 2047:
                raise ValueError('SpaceNet TOA multispectral DN exceeds observed 11-bit product scale')
            # TACO metadata gives 0-based bands: blue=1, green=2, red=4.
            # Rasterio reads 1-based bands, so use [5,3,2] in RGB order.
            source = ms.read([5, 3, 2]).astype(np.float32)
            window = rasterio.windows.Window(WINDOW_OFFSET, WINDOW_OFFSET, 640, 640)
            dst_transform = labels.window_transform(window) * Affine.scale(4, 4)
            aligned = np.zeros((3, 160, 160), dtype=np.float32)
            for band in range(3):
                reproject(source=source[band], destination=aligned[band],
                          src_transform=ms.transform, src_crs=ms.crs, src_nodata=0,
                          dst_transform=dst_transform, dst_crs=labels.crs, dst_nodata=0,
                          resampling=Resampling.bilinear)
            y = yall[WINDOW_OFFSET:WINDOW_OFFSET + 640,
                     WINDOW_OFFSET:WINDOW_OFFSET + 640].astype(np.uint8)
            if y.shape != (640, 640) or aligned.shape != (3, 160, 160):
                raise RuntimeError('Crop grid alignment failed')
            xpatches = np.empty((TILE_COUNT, COARSE, COARSE, 3), dtype=np.float32)
            ypatches = np.empty((TILE_COUNT, FINE, FINE), dtype=np.uint8)
            for rr in range(N_TILES_PER_SIDE):
                for cc in range(N_TILES_PER_SIDE):
                    k = rr * N_TILES_PER_SIDE + cc
                    xpatches[k] = aligned[:, rr*32:(rr+1)*32, cc*32:(cc+1)*32].transpose(1, 2, 0) / 2047.0
                    ypatches[k] = y[rr*128:(rr+1)*128, cc*128:(cc+1)*128]
            np.clip(xpatches, 0, 1, out=xpatches)
            return xpatches, ypatches
