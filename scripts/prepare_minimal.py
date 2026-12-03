"""Recreate manifest-ordered arrays from user-supplied original rasters."""
from pathlib import Path
import argparse
import csv
import json
import shutil
import numpy as np
import rasterio
from PIL import Image


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['dynamic', 'ai4', 'fbp'], required=True)
    p.add_argument('--ids', type=Path, required=True)
    p.add_argument('--sources', type=Path, required=True, help='JSON: scene_id -> {image, label} paths')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', default='test')
    args = p.parse_args()
    rows = list(csv.DictReader(args.ids.open()))
    sources = json.loads(args.sources.read_text())
    if not rows or len({r['crop_id'] for r in rows}) != len(rows):
        raise ValueError('Empty manifest or duplicate crop IDs')
    args.output.mkdir(parents=True, exist_ok=True)
    xs = np.lib.format.open_memmap(args.output / (args.split + '_x.npy'), mode='w+', dtype='float32', shape=(len(rows),32,32,3))
    ys = np.lib.format.open_memmap(args.output / (args.split + '_y.npy'), mode='w+', dtype='uint8', shape=(len(rows),128,128))
    current = None
    for i, row in enumerate(rows):
        scene = row['scene_id']
        if scene != current:
            paths = {}
            for key in ['image', 'label']:
                path = Path(sources[scene][key]).expanduser()
                paths[key] = path if path.is_absolute() else args.sources.resolve().parent / path
            with rasterio.open(paths['image']) as im, rasterio.open(paths['label']) as lab:
                image = im.read(); labels = lab.read()
                assert image.shape[-2:] == labels.shape[-2:]
                if args.dataset in ['dynamic','ai4']:
                    assert im.crs == lab.crs and im.transform == lab.transform
                if args.dataset == 'dynamic':
                    assert image.shape[0] == 4 and labels.shape[0] == 7
                    valid = (labels.sum(0) == 255) & (labels[6] == 0) & np.isfinite(image).all(0) & (image[:3] > 0).any(0)
                    rgb = np.clip(image[[2,1,0]].astype('float32').transpose(1,2,0)/10000,0,1)
                    truth = (labels[1] == 255).astype('uint8')
                elif args.dataset == 'ai4':
                    assert image.dtype == np.uint8 and np.isin(labels[0],[0,1]).all()
                    valid = (im.read_masks([1,2,3]) > 0).all(0)
                    rgb = image[:3].transpose(1,2,0)
                    truth = labels[0].astype('uint8')
                else:
                    # Preserve the four stored bytes exactly, as in the original
                    # workflow; GDAL may color-convert CMYK-tagged TIFFs.
                    Image.MAX_IMAGE_PIXELS = 150_000_000
                    with Image.open(paths['image']) as source:
                        assert source.mode == 'CMYK'
                        image = np.array(source).transpose(2,0,1)
                    assert image.shape[0] == 4 and image.dtype == np.uint8
                    valid = (labels[0] >= 1) & (labels[0] <= 24)
                    rgb = image[1:4].transpose(1,2,0)
                    truth = np.isin(labels[0],[2,3,4,5]).astype('uint8')
            current = scene
        top, left = int(row['top']), int(row['left'])
        y = truth[top:top+128,left:left+128]
        assert y.shape == (128,128) and valid[top:top+128,left:left+128].all(), row['crop_id']
        counts = y.reshape(32,4,32,4).sum((1,3))
        assert int(((counts > 0) & (counts < 16)).sum()) == int(row['mixed_cells']), row['crop_id']
        x = rgb[top:top+128,left:left+128].reshape(32,4,32,4,3).mean((1,3)).astype('float32')
        if args.dataset != 'dynamic':
            x /= 255
        xs[i], ys[i] = x, y
    xs.flush(); ys.flush()
    shutil.copyfile(args.ids, args.output / (args.split + '_ids.csv'))
    print(json.dumps(dict(tiles=len(rows), mixed_cells=sum(int(r['mixed_cells']) for r in rows), output=str(args.output))))


if __name__ == '__main__':
    main()
