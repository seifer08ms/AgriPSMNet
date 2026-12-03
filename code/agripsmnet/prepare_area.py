"""Create nonoverlapping OEM AOIs for independent regional area calibration."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
import rasterio
from .paths import ROOT,assert_output
from .prepare import emit_split,downsample
from .prepare_agriculture import write_csv
from .utils import write_json,sha256


def prepare(source,raw,output):
    source,raw,output=Path(source),Path(raw),assert_output(output)
    protocol=json.loads((source/'protocol.json').read_text())
    geometries=json.loads((source/'geometries.json').read_text())
    records={};areas={};selection={};excluded={}
    for split in ['cal','test']:
        rows=[];cache={'scene':None}
        for region in protocol['geography'][split]:
            scenes=sorted([s for s in geometries if Path(s).parts[1]==region],
                          key=lambda s:hashlib.sha256(('AgriPSMNet-area-v1:'+s).encode()).hexdigest())
            if not scenes:raise ValueError('Region has no audited scenes: '+region)
            scene=scenes[0];relative=Path(*Path(scene).parts[1:]);image=raw/relative
            label=raw/relative.parent.parent/'labels'/relative.name
            mask=np.array(Image.open(label))
            with rasterio.open(image) as ds:
                if mask.shape!=(ds.height,ds.width):raise ValueError('Area image-label alignment failed')
                pixel_area=None
                if ds.crs and ds.crs.is_projected:
                    unit,factor=ds.crs.linear_units_factor
                    pixel_area=abs(ds.transform.a*ds.transform.e-ds.transform.b*ds.transform.d)*factor**2
                areas[region]=dict(scene_id=scene,crs=str(ds.crs) if ds.crs else None,
                    projected_pixel_area_m2=pixel_area,width=ds.width,height=ds.height,
                    pixel_area_definition='native projected raster area' if pixel_area else 'physical area unavailable from projected coordinates')
            valid_crops=invalid_crops=0
            for top in range(0,mask.shape[0]-127,128):
                for left in range(0,mask.shape[1]-127,128):
                    crop=mask[top:top+128,left:left+128]
                    if not np.isin(crop,range(1,9)).all():
                        invalid_crops+=1;continue
                    rows.append(dict(crop_id=f'{split}_{region}_{relative.stem}_{top}_{left}',
                        scene_id=scene,region=region,split=split,top=top,left=left,
                        pixel_area_m2='' if pixel_area is None else pixel_area))
                    valid_crops+=1
            if valid_crops==0:raise ValueError('Selected area scene has no complete labelled crops: '+scene)
            selection[region]=dict(split=split,scene=scene,valid_crops=valid_crops)
            excluded[region]=dict(invalid_crops=invalid_crops,edge_pixels=int(mask.size-(mask.shape[0]//128)*(mask.shape[1]//128)*128**2))
        manifest=output/f'manifests/{split}.csv';write_csv(manifest,rows)
        def loader(row):
            if cache['scene']!=row['scene_id']:
                relative=Path(*Path(row['scene_id']).parts[1:])
                cache.update(scene=row['scene_id'],rgb=np.array(Image.open(raw/relative).convert('RGB')),
                             mask=np.array(Image.open(raw/relative.parent.parent/'labels'/relative.name)))
            top,left=int(row['top']),int(row['left'])
            return downsample(cache['rgb'][top:top+128,left:left+128]),(cache['mask'][top:top+128,left:left+128]==7).astype('uint8')
        records[split]=emit_split(output,split,rows,loader,manifest)
    write_json(output/'aoi_metadata.json',dict(selection=selection,geometry=areas,excluded=excluded))
    write_json(output/'dataset_meta.json',dict(target='agriculture',scale=4,purpose='independent_region_area_evaluation',
        source_protocol_sha256=sha256(source/'protocol.json'),splits=records,
        sampling='One scene per region selected by a fixed image-identifier hash, then a disjoint 128-pixel grid',
        support='Union of fully labelled grid crops; excluded border strips and unknown-labelled crops are not part of evaluated area',
        projected_area_regions=[r for r,a in areas.items() if a['projected_pixel_area_m2'] is not None]))
    print('OEM_AREA_AOIS_READY',json.dumps({k:v['crops'] for k,v in records.items()}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'data/oem_v1')
    p.add_argument('--raw',type=Path,default=Path('/data/OEM_FineDual_v6/raw/OpenEarthMap_wo_xBD'))
    p.add_argument('--output',type=Path,default=ROOT/'data/oem_area_v1')
    prepare(**vars(p.parse_args()))


if __name__=='__main__':main()
