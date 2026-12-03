"""Project boundaries and semantic dataset checks."""
from pathlib import Path
import json,os
ROOT=Path(os.environ.get('AGRIPSMNET_ROOT',Path(__file__).resolve().parents[2])).resolve()

def assert_output(path):
 p=Path(path).expanduser().resolve()
 if not p.is_relative_to(ROOT):raise PermissionError(f'Writable path is outside AgriPSMNet: {p}')
 return p

def assert_agriculture_data(path):
 p=assert_output(path)
 meta=json.loads((p/'dataset_meta.json').read_text())
 if meta.get('target')!='agriculture' or meta.get('scale')!=4:raise ValueError('An audited agriculture dataset is required')
 return meta


def assert_training_data(path):
 meta=assert_agriculture_data(path)
 if meta.get('training_allowed') is False or str(meta.get('purpose','')).startswith('external_'):
  raise PermissionError('This dataset is reserved for external testing; training is prohibited')
 return meta
