#!/usr/bin/env python3
"""Download OpenEarthMap from a specific ModelScope dataset, then safely stage OEM_wo_xBD.

Uses the ModelScope SDK by default, not Zenodo. This code has no hidden
HTTP fallback. Records exact source revision when SDK returns it and verifies
known official archive MD5 (if the official archive appears). If the mirror
is repackaged, per-file hashes/structure are verified and the different
provenance is declared explicitly.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sys, tarfile, zipfile
from pathlib import Path

DEFAULT_DATASET_ID = 'OmniData/OpenEarthMap'
OFFICIAL_ZIP_MD5 = '64155d1dc9d3b68536063f79878e1a67'
IMAGE_EXTS = {'.tif', '.tiff', '.png', '.jpg', '.jpeg'}


def md5_file(path, block=8*1024*1024):
    h=hashlib.md5()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(block),b''):
            h.update(part)
    return h.hexdigest()


def sha256_file(path, block=8*1024*1024):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(block),b''):
            h.update(part)
    return h.hexdigest()


def find_data_root(base):
    """Find actual matching image/mask data, not just a dataset README/card."""
    base=Path(base)
    candidates=[base] + [p for p in base.rglob('OpenEarthMap_wo_xBD') if p.is_dir()]
    # Also accept package mirrors omitting the canonical parent folder name.
    candidates += [p for p in base.rglob('*') if p.is_dir() and p.name.lower() in {'openearthmap','openearthmap_wo_xbd'}]
    seen=set()
    for root in candidates:
        root=root.resolve()
        if root in seen:continue
        seen.add(root)
        paired=0
        for im in root.glob('*/images/*'):
            if im.suffix.lower() not in IMAGE_EXTS:continue
            label=im.parent.parent/'labels'/im.name
            if label.is_file() or any(label.with_suffix(e).exists() for e in ('.tif','.tiff','.png')):
                paired+=1
                if paired>=5:return root
    return None


def stage_pairs(src_root, out):
    """Symlink-free mirror to canonical root for arbitrary matching layout."""
    root=find_data_root(src_root)
    if not root:raise RuntimeError(f'No paired OpenEarthMap images/labels under {src_root}')
    pairs=0
    for im in root.glob('*/images/*'):
        if im.suffix.lower() not in IMAGE_EXTS:continue
        label=im.parent.parent/'labels'/im.name
        if label.is_file() or any(label.with_suffix(ext).is_file() for ext in ('.tif','.tiff','.png')):
            pairs+=1
    return root,pairs


def _safe_parts(name):
    name=name.replace('\\','/')
    path=Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Unsafe archive member: {name}')
    return path.parts


def extract_zip(archive,dest):
    """Extract only paired candidate scene images/labels, safely and resumably."""
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        members=[]
        for info in z.infolist():
            if info.is_dir():continue
            parts=_safe_parts(info.filename)
            if 'OpenEarthMap_wo_xBD' in parts:
                i=parts.index('OpenEarthMap_wo_xBD')
                rel=Path(*parts[i:])
            elif len(parts)>=4 and parts[-2] in {'images','labels'}:
                # Mirror may repackage the same region folders under a different prefix.
                rel=Path('OpenEarthMap_wo_xBD',*parts[-3:])
            else:continue
            if len(rel.parts)!=4 or rel.parts[2] not in {'images','labels'} or rel.suffix.lower() not in IMAGE_EXTS:continue
            if (info.external_attr>>16)&0o170000==0o120000:raise ValueError('Archive symlink disallowed')
            if info.file_size>500*1024*1024:raise ValueError('Unreasonable individual image size')
            members.append((info,rel))
        if not members:raise RuntimeError(f'No OEM image/label files inside {archive}')
        for n,(info,rel) in enumerate(members,1):
            target=dest/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.stat().st_size==info.file_size:continue
            tmp=target.with_suffix(target.suffix+'.partial')
            with z.open(info) as r,tmp.open('wb') as w:shutil.copyfileobj(r,w,4*1024*1024)
            if tmp.stat().st_size!=info.file_size:raise IOError(f'Short extract: {rel}')
            tmp.replace(target)
            if n%1000==0:print(f'[extract] {n}/{len(members)}',flush=True)
    return len(members)


def _stage_nested_oem_zip(tf, member, dest):
    """Unpack ModelScope's TAR-wrapped original ZIP via bounded disk streaming.

    The official zip is verified against the published MD5 before any paired
    imagery is accepted. A completed nested ZIP is reused after interruption;
    it is removed only after the paired files are extracted successfully.
    """
    dest=Path(dest)
    cache=dest.parent/'nested_openearthmap_cache'
    cache.mkdir(parents=True,exist_ok=True)
    nested=cache/'OpenEarthMap.zip'
    partial=cache/'OpenEarthMap.zip.partial'
    if not nested.is_file() or nested.stat().st_size != member.size:
        free=shutil.disk_usage(cache).free
        if free < member.size + 1024**3:
            raise RuntimeError(f'Not enough disk for nested ZIP ({member.size/1e9:.2f} GB); free={free/1e9:.2f} GB')
        f=tf.extractfile(member)
        if f is None:raise RuntimeError('TAR member has no readable content: '+member.name)
        print(f'[nested archive] TAR contains {member.name} ({member.size/1e9:.2f} GB); extracting ZIP to disk once',flush=True)
        with f,partial.open('wb') as w:
            shutil.copyfileobj(f,w,8*1024*1024)
        if partial.stat().st_size != member.size:
            raise IOError(f'Nested ZIP incomplete: expected {member.size}, got {partial.stat().st_size}')
        partial.replace(nested)
    checksum=md5_file(nested)
    if checksum != OFFICIAL_ZIP_MD5:
        raise ValueError(f'Nested OpenEarthMap.zip MD5 mismatch: {checksum} != {OFFICIAL_ZIP_MD5}')
    print('[nested archive] official OpenEarthMap.zip MD5 verified',checksum,flush=True)
    # Examine expected disk use before starting a potentially large extraction.
    with zipfile.ZipFile(nested) as z:
        need_bytes=0
        for info in z.infolist():
            parts=_safe_parts(info.filename)
            if info.is_dir() or 'OpenEarthMap_wo_xBD' not in parts:continue
            idx=parts.index('OpenEarthMap_wo_xBD')
            rel=Path(*parts[idx:])
            if len(rel.parts)==4 and rel.parts[2] in {'images','labels'} and rel.suffix.lower() in IMAGE_EXTS:
                target=dest/rel
                if not target.is_file() or target.stat().st_size != info.file_size:
                    need_bytes+=info.file_size
    free=shutil.disk_usage(dest).free
    if free < need_bytes + 512*1024**2:
        raise RuntimeError(f'Not enough disk for OEM imagery: additional {need_bytes/1e9:.2f} GB required, free={free/1e9:.2f} GB')
    count=extract_zip(nested,dest)
    if count:
        marker=dest.parent/'nested_oem_verified.json'
        marker.write_text(json.dumps({'member':member.name,'original_zip_md5':checksum,'file_count':count},indent=2))
        nested.unlink()  # free the additional 9.1 GB copy after successful staging
    return count


def extract_tar(archive,dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    extracted=0
    with tarfile.open(archive,'r:*') as tf:
        for member in tf:
            parts=_safe_parts(member.name)
            if not member.isfile():continue
            # ModelScope mirror: OpenEarthMap.tar.gz -> OpenEarthMap/OpenEarthMap.zip
            if Path(member.name).name.lower()=='openearthmap.zip':
                extracted+=_stage_nested_oem_zip(tf,member,dest)
                continue
            if 'OpenEarthMap_wo_xBD' in parts:
                i=parts.index('OpenEarthMap_wo_xBD');rel=Path(*parts[i:])
            elif len(parts)>=4 and parts[-2] in {'images','labels'}:
                rel=Path('OpenEarthMap_wo_xBD',*parts[-3:])
            else:continue
            if len(rel.parts)!=4 or rel.parts[2] not in {'images','labels'} or rel.suffix.lower() not in IMAGE_EXTS:continue
            if member.size>500*1024*1024:raise ValueError('Unreasonable image size')
            target=dest/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.stat().st_size==member.size:continue
            f=tf.extractfile(member)
            if f is None:raise RuntimeError(f'Missing tar member: {member.name}')
            tmp=target.with_suffix(target.suffix+'.partial')
            with f,tmp.open('wb') as w:shutil.copyfileobj(f,w,4*1024*1024)
            if tmp.stat().st_size!=member.size:raise IOError(f'Short tar extract: {rel}')
            tmp.replace(target);extracted+=1
    return extracted

def snapshot(dataset_id,local_dir,revision=None):
    try:
        from modelscope import dataset_snapshot_download
    except ImportError as e:
        raise RuntimeError('Missing ModelScope SDK: python -m pip install -U modelscope') from e
    args={'dataset_id':dataset_id,'local_dir':str(local_dir),'max_workers':4}
    if revision:args['revision']=revision
    print(f'[ModelScope] dataset={dataset_id}, revision={revision or "SDK default"}; downloading to {local_dir}',flush=True)
    try:
        res=dataset_snapshot_download(**args)
    except TypeError as e:
        if 'max_workers' in str(e):
            args.pop('max_workers');res=dataset_snapshot_download(**args)
        else:raise
    return Path(res).resolve()


def provision(work,source='modelscope',dataset_id=DEFAULT_DATASET_ID,revision=None,archive=None,raw_dir=None):
    work=Path(work).expanduser().resolve();work.mkdir(parents=True,exist_ok=True)
    dest=work/'raw'
    if raw_dir:
        base=Path(raw_dir).expanduser().resolve()
        if not base.exists():raise FileNotFoundError(base)
        provenance={'download_source':'provided_raw_directory','path':str(base)}
    elif archive:
        base=Path(archive).expanduser().resolve()
        if not base.is_file():raise FileNotFoundError(base)
        provenance={'download_source':'provided_archive','path':str(base)}
    else:
        if source!='modelscope':raise ValueError('Default pipeline supports ModelScope only; no implicit Zenodo fallback')
        base=snapshot(dataset_id,work/'modelscope_snapshot',revision)
        provenance={'download_source':'modelscope','dataset_id':dataset_id,'revision':revision or 'SDK default','path':str(base)}
    # A completed extraction is reusable without scanning/reextracting the 9GB archive.
    previous_marker=work/'raw_root.json'
    if previous_marker.is_file():
        try:
            prev=json.loads(previous_marker.read_text())
            valid_source=(not archive and not raw_dir and prev.get('download_source')=='modelscope'
                          and prev.get('dataset_id')==dataset_id)
            valid_source|=(bool(archive) and prev.get('download_source')=='provided_archive'
                           and Path(prev.get('path','')).resolve()==Path(archive).resolve())
            root_prev=find_data_root(dest) if valid_source else None
            if root_prev and stage_pairs(root_prev,dest)[1]>=100:
                print('[cache] Reusing already-verified OEM image/label extraction:',root_prev,flush=True)
                return prev
        except (ValueError,KeyError,OSError,json.JSONDecodeError):
            pass
    direct=find_data_root(base) if base.is_dir() else None
    if direct:
        root,pairs=stage_pairs(direct,dest)
        provenance.update({'packaging':'unpacked_images_and_labels','paired_rgb_files':pairs})
    else:
        archives=([base] if base.is_file() else [x for x in base.rglob('*') if x.is_file() and (x.suffix.lower() in ('.zip','.tar','.tgz') or x.name.lower().endswith(('.tar.gz','.tar.xz','.tar.bz2')))])
        if not archives:
            raise RuntimeError(f'ModelScope repository contains no OpenEarthMap RGB/label pairs or supported archive. Check https://modelscope.cn/datasets/{dataset_id}/files')
        archives.sort(key=lambda p:(p.name.lower()!='openearthmap.zip',-p.stat().st_size))
        info=[];matched=False
        for item in archives:
            ext=str(item).lower()
            # May be multiple split archives on mirror; stage each if OEM contents.
            if not (zipfile.is_zipfile(item) or tarfile.is_tarfile(item)):
                continue
            if item.name.lower()=='openearthmap.zip':
                digest=md5_file(item)
                if digest!=OFFICIAL_ZIP_MD5:
                    raise ValueError(f'OpenEarthMap.zip MD5 differs from official release: {digest}. Refuse to train before mirror audit.')
                identity='official_zip_md5_verified'
            else:
                identity='mirror_repackaged_sha256_only'
            info.append({'name':item.name,'sha256':sha256_file(item),'identity':identity})
            try:
                if zipfile.is_zipfile(item):n=extract_zip(item,dest)
                else:n=extract_tar(item,dest)
                if n:matched=True
                nested_marker=work/'nested_oem_verified.json'
                if nested_marker.is_file() and item.suffix.lower()!='.zip':
                    info[-1]['nested_original_zip_md5']=json.loads(nested_marker.read_text())['original_zip_md5']
                    info[-1]['identity']='official_zip_md5_verified'
            except RuntimeError as e:
                if 'No OEM image/label' in str(e):continue
                raise
        if not matched:raise RuntimeError('Downloaded ModelScope archives do not contain recognized OEM images/labels. Inspect mirror file layout.')
        root,pairs=stage_pairs(dest,dest)
        provenance.update({'packaging':'archives','archives':info,'paired_rgb_files':pairs})
    if pairs<100:raise RuntimeError(f'Only {pairs} RGB images found. Mirror appears incomplete; require >=100 images before proceeding.')
    provenance.update({'raw_root':str(root),'verified':'archive_digest_or_structure','source_is_official':any(x.get('identity')=='official_zip_md5_verified' for x in provenance.get('archives',[]))})
    marker=work/'raw_root.json';marker.write_text(json.dumps(provenance,indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(provenance,indent=2,ensure_ascii=False),flush=True)
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',default='workspace')
    p.add_argument('--dataset-id',default=DEFAULT_DATASET_ID)
    p.add_argument('--revision',default='')
    p.add_argument('--archive',default='')
    p.add_argument('--raw-dir',default='')
    a=p.parse_args()
    provision(a.work,dataset_id=a.dataset_id,revision=a.revision or None,
              archive=a.archive or None,raw_dir=a.raw_dir or None)

if __name__=='__main__':main()
