"""Prepare LoveDA agricultural masks from the unchanged original labelled archive."""
import argparse,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from .paths import ROOT,assert_output
from .prepare import emit_split,downsample,read_csv
from .prepare_agriculture import write_csv
from .utils import sha256,write_json

EXPECTED='91632a1e10d0014dda2b7805886a6bbfcbb9dac97c7da3db60a9abe4a5cab299'


def prepare(archive,output,area_output,manifest):
    archive=Path(archive);output=assert_output(output);area_output=assert_output(area_output);manifest=Path(manifest)
    digest=sha256(archive)
    if digest!=EXPECTED:raise ValueError('LoveDA archive hash differs from the verified public validation archive')
    spatial=read_csv(manifest);area=[];scene_audit=[]
    if len({r['crop_id'] for r in spatial})!=len(spatial):raise ValueError('Duplicate spatial crops')
    scenes=sorted({r['scene_id'] for r in spatial})
    with zipfile.ZipFile(archive) as z:
        corrupt=z.testzip()
        if corrupt:raise ValueError('Archive CRC failure: '+corrupt)
        for i,scene in enumerate(scenes):
            labels=np.array(Image.open(io.BytesIO(z.read(scene.replace('/images_png/','/masks_png/')))))
            if labels.ndim!=2 or not np.isin(labels,range(8)).all():raise ValueError('Unexpected LoveDA classes')
            h,w=labels.shape;domain=scene.split('/')[1];valid_count=0
            for top in range(0,h-127,128):
                for left in range(0,w-127,128):
                    crop=labels[top:top+128,left:left+128]
                    if (crop>0).all():
                        area.append(dict(crop_id=f'{scene}:{top}:{left}',scene_id=scene,region=domain,top=top,left=left));valid_count+=1
            scene_audit.append(dict(scene_id=scene,domain=domain,width=w,height=h,valid_area_crops=valid_count,
                                    class_pixels={str(k):int((labels==k).sum()) for k in range(8)},geographic_coordinates_available=False))
            if (i+1)%200==0:print('LOVEDA_AUDIT',i+1,len(scenes),flush=True)
        for folder,rows,purpose in [(output,spatial,'external_spatial_test'),(area_output,area,'external_area_test')]:
            folder.mkdir(parents=True,exist_ok=True)
            protocol=dict(target='agriculture',scale=4,dataset='LoveDA',purpose=purpose,training_allowed=False,validation_allowed=False,calibration_allowed=False,
                          reference_class='Agriculture',agriculture_label=7,invalid_label=0,source_partition='published labelled validation partition',
                          source_archive_sha256=digest,source_scenes=len(scenes),region_key='Urban/Rural domain; source scene retained separately',
                          geographic_coordinates_available=False,native_GSD_m_nominal=.3,input_GSD_m_nominal=1.2,
                          sampling='published 16-location nonoverlapping manifest per scene, invalid excluded' if folder==output else 'complete nonoverlapping 128x128 grid',
                          resolution_protocol='Synthetic fourfold spatial averaging of RGB; labels at native resolution')
            existing=folder/'protocol.json'
            if existing.exists() and json.loads(existing.read_text())!=protocol:raise ValueError('LoveDA protocol changed')
            write_json(existing,protocol);new_manifest=folder/'manifests/test.csv';write_csv(new_manifest,rows);cache={'scene':None}
            def loader(row):
                scene=row['scene_id']
                if scene!=cache['scene']:
                    cache.update(scene=scene,rgb=np.array(Image.open(io.BytesIO(z.read(scene))).convert('RGB')),
                                 label=np.array(Image.open(io.BytesIO(z.read(scene.replace('/images_png/','/masks_png/'))))))
                top,left=int(row['top']),int(row['left']);label=cache['label'][top:top+128,left:left+128]
                if not np.isin(label,range(1,8)).all():raise ValueError('LoveDA crop contains invalid label pixels')
                return downsample(cache['rgb'][top:top+128,left:left+128]),(label==7).astype('uint8')
            result=emit_split(folder,'test',rows,loader,new_manifest)
            write_json(folder/'scene_audit.json',scene_audit);write_json(folder/'dataset_meta.json',dict(protocol,splits={'test':result},scene_audit_sha256=sha256(folder/'scene_audit.json')))
            print('LOVEDA_AGRICULTURE_READY',purpose,len(rows),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path('/data/code/segment-datasets/2021LoveDA/Val.zip'))
    p.add_argument('--output',type=Path,default=ROOT/'data/loveda_external_v1');p.add_argument('--area-output',type=Path,default=ROOT/'data/loveda_area_external_v1')
    p.add_argument('--manifest',type=Path,default=ROOT/'code/manifests/loveda/test_ids.csv')
    prepare(**vars(p.parse_args()))
if __name__=='__main__':main()
