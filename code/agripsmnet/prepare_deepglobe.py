"""Prepare DeepGlobe as external testing only, with scene-preserving identifiers."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
from .paths import ROOT,assert_output
from .prepare import emit_split,downsample
from .prepare_agriculture import write_csv
from .utils import sha256,write_json

PALETTE=np.array([(0,255,255),(255,255,0),(255,0,255),(0,255,0),(0,0,255),(255,255,255),(0,0,0)],dtype=np.uint8)


def prepare(raw,output,area_output):
    raw=Path(raw);output=assert_output(output);area_output=assert_output(area_output)
    pairs={}
    for p in sorted(raw.rglob('*_sat.jpg')):
        identity=p.name.removesuffix('_sat.jpg');label=p.parent.parent/'masks'/f'{identity}_mask.png'
        if not label.is_file():raise FileNotFoundError(label)
        if identity in pairs:raise ValueError('Duplicated source scene identifier: '+identity)
        pairs[identity]=(p,label)
    if len(pairs)!=803:raise ValueError(f'Expected the 803 public labelled DeepGlobe scenes, found {len(pairs)}')
    spatial=[];area=[];scene_records=[];image_hashes={}
    for i,(identity,(image,label)) in enumerate(sorted(pairs.items())):
        with Image.open(image) as im:width,height=im.size;exif_present=bool(im.getexif())
        color=np.array(Image.open(label).convert('RGB'))
        if color.shape!=(height,width,3):raise ValueError('Image/label alignment differs: '+identity)
        valid=np.zeros((height,width),bool);hist={}
        for name,rgb in zip(['urban','agriculture','rangeland','forest','water','barren','unknown'],PALETTE,strict=True):
            selected=np.all(color==rgb,axis=-1);hist[name]=int(selected.sum())
            if name!='unknown':valid|=selected
        hist['unmapped']=int(height*width-sum(hist.values()))
        digest=sha256(image)
        if digest in image_hashes:raise ValueError('Exact duplicate source images: '+identity+'/'+image_hashes[digest])
        image_hashes[digest]=identity
        spatial_valid=area_valid=0
        # Nine positions are fixed from image dimensions before reading class fractions.
        tops=sorted(set([0,((height-128)//8)*4,((height-128)//4)*4]))
        lefts=sorted(set([0,((width-128)//8)*4,((width-128)//4)*4]))
        base=dict(scene_id=identity,region=identity,split='test',source_partition=image.parent.parent.name,
                  source_image=str(image.relative_to(raw)),source_label=str(label.relative_to(raw)))
        for top in tops:
            for left in lefts:
                if valid[top:top+128,left:left+128].all():
                    spatial.append(dict(base,crop_id=f'deepglobe_{identity}_{top}_{left}',top=top,left=left));spatial_valid+=1
        for top in range(0,height-127,128):
            for left in range(0,width-127,128):
                if valid[top:top+128,left:left+128].all():
                    area.append(dict(base,crop_id=f'deepglobe_area_{identity}_{top}_{left}',top=top,left=left));area_valid+=1
        scene_records.append(dict(scene_id=identity,width=width,height=height,image_sha256=digest,label_sha256=sha256(label),
                                  class_pixels=hist,spatial_crops=spatial_valid,area_crops=area_valid,exif_present=exif_present,
                                  area_grid_candidates=(height//128)*(width//128),spatial_grid_candidates=len(tops)*len(lefts)))
        if (i+1)%100==0:print('DEEPGLOBE_AUDIT',i+1,len(pairs),flush=True)
    for folder,rows,purpose in [(output,spatial,'external_spatial_test'),(area_output,area,'external_area_test')]:
        folder.mkdir(parents=True,exist_ok=True)
        protocol=dict(target='agriculture',scale=4,dataset='DeepGlobe',purpose=purpose,training_allowed=False,
                      validation_allowed=False,calibration_allowed=False,reference_class='Agriculture',agriculture_RGB=[255,255,0],
                      unknown_RGB=[0,0,0],unmapped_color_policy='exclude complete crop if any pixel is unknown or unmapped',
                      sampling='nine predetermined disjoint image locations' if folder==output else 'complete disjoint 128-pixel grid',
                      region_key='source_scene_identifier',geographic_coordinates_available=False,source_scenes=803,
                      native_GSD_m_nominal=.5,input_GSD_m_nominal=2.,resolution_protocol='Synthetic fourfold spatial aggregation of RGB; original land-cover labels remain at native resolution')
        identity_file=folder/'protocol.json'
        if identity_file.exists() and json.loads(identity_file.read_text())!=protocol:raise ValueError('Existing external dataset protocol changed')
        write_json(identity_file,protocol);manifest=folder/'manifests/test.csv';write_csv(manifest,rows)
        cache={'scene':None}
        def loader(row):
            if cache['scene']!=row['scene_id']:
                cache.update(scene=row['scene_id'],rgb=np.array(Image.open(raw/row['source_image']).convert('RGB')),
                             label=np.array(Image.open(raw/row['source_label']).convert('RGB')))
            top,left=int(row['top']),int(row['left'])
            return downsample(cache['rgb'][top:top+128,left:left+128]),np.all(cache['label'][top:top+128,left:left+128]==PALETTE[1],axis=-1).astype('uint8')
        result=emit_split(folder,'test',rows,loader,manifest)
        write_json(folder/'scene_audit.json',scene_records)
        write_json(folder/'dataset_meta.json',dict(protocol,splits={'test':result},scenes_with_valid_support=len({r['scene_id'] for r in rows}),scene_audit_sha256=sha256(folder/'scene_audit.json')))
        print('DEEPGLOBE_EXTERNAL_READY',purpose,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'data/raw/deepglobe/scenes/data')
    p.add_argument('--output',type=Path,default=ROOT/'data/deepglobe_external_v1')
    p.add_argument('--area-output',type=Path,default=ROOT/'data/deepglobe_area_external_v1')
    prepare(**vars(p.parse_args()))

if __name__=='__main__':main()
