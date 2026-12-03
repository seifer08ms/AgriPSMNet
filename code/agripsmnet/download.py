"""Pinned data downloads with streaming, retry and local-cache reuse."""
from pathlib import Path
import os
import time
import requests
from .utils import sha256

HF_ENDPOINT=os.environ.get('HF_ENDPOINT','https://hf-mirror.com').rstrip('/')
INRIA_REPO='blanchon/INRIA-Aerial-Image-Labeling'
INRIA_REV='98acad6712f12bb938bb0a8cf025bbace114c7e5'
SPACENET_REPO='isp-uv-es/spacenet2-taco'
SPACENET_REV='a59dac48712c176bfe1b6e3b159c38d6fa17a437'
MASS_REPO='asolodin/massachusetts_roads_dataset'
MASS_REV='b0627e2e7d347180c974667d7db046f4374f3c60'
LOVEDA_URL='https://zenodo.org/records/5706578/files/Val.zip?download=1'


def hf_url(repo,revision,path):
    return f'{HF_ENDPOINT}/datasets/{repo}/resolve/{revision}/{path}'


def download_file(url,destination,expected_sha=None,retries=6):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file():
        if expected_sha is None or sha256(destination)==expected_sha:return destination
        raise ValueError(f'Cached file failed SHA-256 verification: {destination}')
    part=destination.with_suffix(destination.suffix+'.part')
    for attempt in range(retries):
        try:
            offset=part.stat().st_size if part.exists() else 0
            headers={'Accept-Encoding':'identity'}
            if offset:headers['Range']=f'bytes={offset}-'
            with requests.get(url,headers=headers,stream=True,timeout=(30,180)) as response:
                # A complete partial file can produce 416 after a transfer interrupted at EOF.
                if response.status_code==416 and expected_sha and part.exists() and sha256(part)==expected_sha:
                    part.replace(destination);return destination
                response.raise_for_status()
                append=offset>0 and response.status_code==206
                if response.status_code==206:
                    content_range=response.headers.get('Content-Range','')
                    if not content_range.startswith(f'bytes {offset}-'):
                        raise IOError(f'Unexpected Content-Range: {content_range}')
                total=0
                with part.open('ab' if append else 'wb') as handle:
                    for block in response.iter_content(4<<20):
                        if block:handle.write(block);total+=len(block)
                advertised=response.headers.get('Content-Length')
                if advertised and total!=int(advertised):raise IOError('Incomplete HTTP response')
            if expected_sha and sha256(part)!=expected_sha:
                raise IOError(f'Download failed SHA-256 verification: {url}')
            part.replace(destination);return destination
        except (requests.RequestException,IOError) as exc:
            if attempt==retries-1:raise
            print(f'Download retry {attempt+1}/{retries}: {exc}',flush=True)
            time.sleep(min(2*(attempt+1),10))
    raise RuntimeError('Download did not complete')


def download_range(url,destination,start,end,retries=6):
    destination=Path(destination);expected=end-start+1
    if destination.exists() and destination.stat().st_size==expected:return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(retries):
        try:
            headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}
            with requests.get(url,headers=headers,stream=True,timeout=(30,180)) as response:
                response.raise_for_status()
                actual=response.headers.get('Content-Range','')
                if response.status_code!=206 or not actual.startswith(f'bytes {start}-{end}/'):
                    raise IOError(f'Server did not honor the byte range: {actual}')
                part=destination.with_suffix('.part');size=0
                with part.open('wb') as handle:
                    for block in response.iter_content(4<<20):
                        if block:handle.write(block);size+=len(block)
                if size!=expected:raise IOError('Incomplete byte range')
                part.replace(destination);return destination
        except (requests.RequestException,IOError) as exc:
            if attempt==retries-1:raise
            print(f'Range retry {attempt+1}/{retries}: {exc}',flush=True)
            time.sleep(min(2*(attempt+1),10))
    raise RuntimeError('Range download did not complete')
