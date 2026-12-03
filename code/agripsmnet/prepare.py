"""Prepare the fixed OEM training split and four external evaluation datasets."""
import argparse
import csv
import io
import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from .download import download_file,download_range,hf_url,INRIA_REPO,INRIA_REV,SPACENET_REPO,SPACENET_REV,MASS_REPO,MASS_REV,LOVEDA_URL
from .utils import sha256,write_json,fingerprint

PACKAGE=Path(__file__).resolve().parent.parent
MANIFESTS=PACKAGE/'manifests'
DATASETS=('oem','inria','spacenet2','loveda','massachusetts')


def read_csv(path,limit=None):
    with Path(path).open(newline='') as handle:rows=list(csv.DictReader(handle))
    return rows[:limit] if limit is not None else rows


def downsample(rgb):
    if rgb.shape!=(128,128,3) or rgb.dtype!=np.uint8:raise ValueError('Expected 128x128 uint8 RGB')
    return rgb.reshape(32,4,32,4,3).mean((1,3)).astype(np.float32)/255.


def emit_split(out,split,rows,loader,manifest_source,nchw=False,limit=None):
    out.mkdir(parents=True,exist_ok=True)
    contract=dict(source_manifest_sha256=sha256(manifest_source),limit=limit,nchw=nchw,version=1)
    marker=out/f'{split}_complete.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        if previous['contract']!=contract:raise ValueError(f'{out} was prepared with different options; choose another work directory')
        for name,expected in previous['files'].items():
            if sha256(out/name)!=expected:raise ValueError(f'Prepared file changed: {out/name}')
        print('REUSE DATA',out.name,split,flush=True);return previous
    if not rows:raise ValueError('Empty crop manifest')
    xshape=(len(rows),3,32,32) if nchw else (len(rows),32,32,3)
    xp,yp=out/f'{split}_x.npy.partial',out/f'{split}_y.npy.partial'
    x=np.lib.format.open_memmap(xp,mode='w+',dtype='float32',shape=xshape)
    y=np.lib.format.open_memmap(yp,mode='w+',dtype='uint8',shape=(len(rows),128,128))
    mixed=0
    for index,row in enumerate(rows):
        low,mask=loader(row)
        if low.shape!=(32,32,3) or mask.shape!=(128,128):raise ValueError('Incorrect crop shape')
        if not np.isin(mask,[0,1]).all():raise ValueError('Mask must be binary')
        x[index]=low.transpose(2,0,1) if nchw else low;y[index]=mask
        counts=mask.reshape(32,4,32,4).sum((1,3));mixed+=int(((counts>0)&(counts<16)).sum())
        if (index+1)%1000==0 or index+1==len(rows):print('PREPARE',out.name,split,index+1,len(rows),flush=True)
    x.flush();y.flush();del x,y
    xp.replace(out/f'{split}_x.npy');yp.replace(out/f'{split}_y.npy')
    ids=out/f'{split}_ids.csv'
    # Preserve the published crop order and identifier spelling.
    with ids.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    record=dict(contract=contract,crops=len(rows),mixed_blocks=mixed,
                files={f'{split}_{name}':sha256(out/f'{split}_{name}') for name in ['x.npy','y.npy','ids.csv']})
    write_json(marker,record);return record


def finalize(out,records,dataset):
    write_json(out/'dataset_meta.json',dict(dataset=dataset,factor=4,fine_side=128,coarse_side=32,
                fraction_source='Exact 4x4 target-class counts derived from reference masks',splits=records,
                manifest_sha256=fingerprint(records)))


def oem(args):
    from .oem_download import provision,find_data_root
    if args.oem_raw:
        root=find_data_root(args.oem_raw)
        if root is None:raise FileNotFoundError(f'No OEM image/label pairs under {args.oem_raw}')
    else:
        cache=args.work_dir/'downloads/oem'
        marker=cache/'raw_root.json'
        if marker.exists() and Path(json.loads(marker.read_text())['raw_root']).is_dir():
            root=Path(json.loads(marker.read_text())['raw_root'])
        else:root=Path(provision(cache)['raw_root'])
    if args.download_only:return
    for task,label_id in [('building',8),('roads',4)]:
        out=args.work_dir/f'data/oem_{task}';records={};last={'path':None}
        regions=[]
        for split,source in [('train','train'),('val','validation'),('test','test')]:
            coords=read_csv(MANIFESTS/'oem'/f'{source}_manifest.csv',args.limit)
            idsfile=MANIFESTS/f'oem_{task}'/f'{split}_ids.csv';rows=read_csv(idsfile,args.limit)
            if len(coords)!=len(rows):raise ValueError('OEM coordinate/identity manifests differ')
            indexed={row['crop_id']:coordinate for row,coordinate in zip(rows,coords,strict=True)}
            regions.append({r['region'] for r in rows})
            def loader(row):
                coord=indexed[row['crop_id']];relative=Path(coord['rgb_path'])
                if relative.parts[0]==root.name:relative=Path(*relative.parts[1:])
                rgbpath=root/relative
                label_relative=Path(coord['label_path'])
                if label_relative.parts[0]==root.name:label_relative=Path(*label_relative.parts[1:])
                if last['path']!=rgbpath:
                    last.update(path=rgbpath,rgb=np.array(Image.open(rgbpath).convert('RGB')),label=np.array(Image.open(root/label_relative)))
                top,left=int(coord['top']),int(coord['left'])
                labels=last['label'][top:top+128,left:left+128]
                if labels.ndim!=2 or not np.isin(labels,range(1,9)).all():raise ValueError('Expected OEM index1 labels (1..8) without invalid pixels')
                return downsample(last['rgb'][top:top+128,left:left+128]),(labels==label_id).astype('uint8')
            records[split]=emit_split(out,split,rows,loader,idsfile,nchw=task=='building',limit=args.limit)
        if any(regions[a]&regions[b] for a,b in [(0,1),(0,2),(1,2)]):raise ValueError('OEM regions overlap across splits')
        finalize(out,records,f'OpenEarthMap {task}')


def inria(args):
    idsfile=MANIFESTS/'inria/test_ids.csv';rows=read_csv(idsfile,args.limit)
    cache=args.inria_raw or args.work_dir/'downloads/inria';cache=Path(cache)
    last={'tile':None}
    def paths(tile):
        image,label=cache/f'{tile}_rgb.tif',cache/f'{tile}_label.tif'
        # Also accept the dataset's original data/train/images + gt layout.
        for candidate in [cache/'data/train',cache/'train',cache]:
            if (candidate/'images'/f'{tile}.tif').exists() and (candidate/'gt'/f'{tile}.tif').exists():
                return candidate/'images'/f'{tile}.tif',candidate/'gt'/f'{tile}.tif'
        return image,label
    def acquire(tile):
        image,label=paths(tile)
        if args.inria_raw:
            if not image.is_file() or not label.is_file():raise FileNotFoundError(f'Missing Inria files for {tile} in {cache}')
        else:
            download_file(hf_url(INRIA_REPO,INRIA_REV,f'data/train/images/{tile}.tif'),image)
            download_file(hf_url(INRIA_REPO,INRIA_REV,f'data/train/gt/{tile}.tif'),label)
        return image,label
    if args.download_only:
        for tile in dict.fromkeys(r['source_tile'] for r in rows):acquire(tile)
        return
    def loader(row):
        tile=row['source_tile']
        if last['tile']!=tile:
            image,label=acquire(tile);last.update(tile=tile,rgb=Image.open(image).convert('RGB'),label=Image.open(label).copy())
        top,left=int(row['top']),int(row['left']);box=(left,top,left+128,top+128)
        rgb=np.array(last['rgb'].crop(box));label=np.array(last['label'].crop(box))
        if not np.isin(label,[0,255]).all():raise ValueError('Unexpected Inria label encoding')
        return downsample(rgb),(label==255).astype('uint8')
    out=args.work_dir/'data/inria';record=emit_split(out,'test',rows,loader,idsfile,limit=args.limit)
    finalize(out,{'test':record},'Inria')


def spacenet2(args):
    from .spacenet import decode_scene
    idsfile=MANIFESTS/'spacenet2/test_ids.csv';rows=read_csv(idsfile,args.limit)
    metadata=read_csv(MANIFESTS/'spacenet2/labeled_test_manifest.csv')
    by_id={int(row['sample_id']):row for row in metadata}
    cache=args.work_dir/'downloads/spacenet2';last={'sample_id':None}
    url=hf_url(SPACENET_REPO,SPACENET_REV,'spacenet2.0000.zip')
    def acquire(sample_id):
        row=by_id[sample_id];start=min(int(row['offset_ms']),int(row['offset_buildings']))
        end=max(int(row['offset_ms'])+int(row['size_ms']),int(row['offset_buildings'])+int(row['size_buildings']))-1
        return download_range(url,cache/f'{sample_id}.bin',start,end),start,row
    if args.download_only:
        for sample_id in dict.fromkeys(int(r['sample_id']) for r in rows):acquire(sample_id)
        return
    def loader(row):
        sample_id=int(row['sample_id'])
        if last['sample_id']!=sample_id:
            path,start,metadata=acquire(sample_id)
            x,y=decode_scene(SimpleNamespace(**metadata),path.read_bytes(),start)
            last.update(sample_id=sample_id,x=x,y=y)
        i=int(row['row'])*5+int(row['col'])
        return last['x'][i],last['y'][i]
    out=args.work_dir/'data/spacenet2';record=emit_split(out,'test',rows,loader,idsfile,limit=args.limit)
    finalize(out,{'test':record},'SpaceNet 2')


def loveda(args):
    archive=args.loveda_archive or args.work_dir/'downloads/loveda/Val.zip'
    expected=json.loads((MANIFESTS/'loveda/dataset_meta.json').read_text())['details']['source_sha256']
    if args.loveda_archive:
        if sha256(archive)!=expected:raise ValueError('LoveDA Val.zip differs from the fixed benchmark archive')
    else:download_file(LOVEDA_URL,archive,expected_sha=expected)
    if args.download_only:return
    idsfile=MANIFESTS/'loveda/test_ids.csv';rows=read_csv(idsfile,args.limit);last={'scene':None}
    with zipfile.ZipFile(archive) as zipped:
        def loader(row):
            scene=row['scene_id']
            if last['scene']!=scene:
                last.update(scene=scene,rgb=np.array(Image.open(io.BytesIO(zipped.read(scene))).convert('RGB')),
                            label=np.array(Image.open(io.BytesIO(zipped.read(scene.replace('/images_png/','/masks_png/'))))))
            top,left=int(row['top']),int(row['left']);label=last['label'][top:top+128,left:left+128]
            if not np.isin(label,range(1,8)).all():raise ValueError('LoveDA selection includes invalid labels')
            return downsample(last['rgb'][top:top+128,left:left+128]),(label==3).astype('uint8')
        out=args.work_dir/'data/loveda';record=emit_split(out,'test',rows,loader,idsfile,limit=args.limit)
    finalize(out,{'test':record},'LoveDA validation partition')


def massachusetts(args):
    import pyarrow.parquet as pq
    path=args.massachusetts_parquet or args.work_dir/'downloads/massachusetts/test.parquet'
    expected=json.loads((MANIFESTS/'massachusetts/dataset_meta.json').read_text())['details']['parquet_sha256']
    if args.massachusetts_parquet:
        if sha256(path)!=expected:raise ValueError('Massachusetts parquet differs from the fixed revision')
    else:download_file(hf_url(MASS_REPO,MASS_REV,'data/test-00000-of-00001.parquet'),path,expected_sha=expected)
    if args.download_only:return
    table=pq.read_table(path).to_pylist()
    if len(table)!=49:raise ValueError('Expected 49 Massachusetts test scenes')
    by_scene={(row['image'].get('path') or f'massachusetts_test_{index:03d}'):row for index,row in enumerate(table)}
    idsfile=MANIFESTS/'massachusetts/test_ids.csv';rows=read_csv(idsfile,args.limit);last={'scene':None}
    def loader(row):
        scene=row['scene_id']
        if last['scene']!=scene:
            content=by_scene[scene]
            last.update(scene=scene,rgb=np.array(Image.open(io.BytesIO(content['image']['bytes'])).convert('RGB')),
                        label=np.array(Image.open(io.BytesIO(content['label']['bytes'])).convert('L')))
        top,left=int(row['top']),int(row['left']);label=last['label'][top:top+128,left:left+128]
        if not np.isin(label,[0,255]).all():raise ValueError('Unexpected Massachusetts mask encoding')
        return downsample(last['rgb'][top:top+128,left:left+128]),(label==255).astype('uint8')
    out=args.work_dir/'data/massachusetts';record=emit_split(out,'test',rows,loader,idsfile,limit=args.limit)
    finalize(out,{'test':record},'Massachusetts roads test')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['all',*DATASETS],default='all')
    p.add_argument('--work-dir',type=Path,default=Path('workspace'))
    p.add_argument('--oem-raw',type=Path)
    p.add_argument('--inria-raw',type=Path)
    p.add_argument('--loveda-archive',type=Path)
    p.add_argument('--massachusetts-parquet',type=Path)
    p.add_argument('--download-only',action='store_true')
    p.add_argument('--limit',type=int,help='Prepare only the first N fixed patches for a short check')
    return p


def main():
    p=parser();args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    for dataset in DATASETS if args.dataset=='all' else [args.dataset]:globals()[dataset](args)

if __name__=='__main__':main()
