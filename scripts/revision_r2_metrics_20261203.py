"""Audit conditional mixed-cell recovery using the frozen R1 predictions."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
R=Path(__file__).resolve().parents[1];A=R/'audit/reviewer_round2_20261203';A.mkdir(exist_ok=True)
conditions={'clean':(0.,0.),'random025':(0.,.025),'random05':(0.,.05),'random10':(0.,.1),'biased20':(.2,.1)}
results=[];checks=[];hashes={}
for ds in ['dynamic','ai4']:
 data=R/f'data/{ds}_training_v1'
 y=np.load(data/'test_y.npy',mmap_mode='r');ids=list(csv.DictReader((data/'test_ids.csv').open()))
 refs=y.reshape(len(y),32,4,32,4).sum((2,4)).astype('int64');mixed=(refs>0)&(refs<16)
 for seed in [17,42,73]:
  eps=np.stack([np.random.default_rng(int.from_bytes(hashlib.sha256(f"r1-fraction/{seed}/{row['crop_id']}".encode()).digest()[:8],'little')).standard_normal((1,32,32))[0] for row in ids]).astype('float32')
  for cond,(bias,sd) in conditions.items():
   f=np.clip(refs.astype('float32')/np.float32(16)+np.float32(bias)+np.float32(sd)*eps,0,1)
   n=np.floor(f*np.float32(16)+np.float32(.5)).astype('int64');correct=n==refs
   expected={row['crop_id']:{'mixed_cells':int(mixed[i].sum()),'nll_infinite_cells':int((mixed[i]&~correct[i]).sum()),'count_correct':int(correct[i].sum())} for i,row in enumerate(ids)}
   folders=sorted((R/f'runs/reviewer_experiments_20261128/{ds}/seed_{seed}').glob(f'*/{cond}/per_crop.csv.gz'))
   folders=[p for p in folders if p.parent.parent.name not in ['hard','ps_srm','l2_srm']]
   assert len(folders)==10,(ds,seed,cond,len(folders))
   for path in folders:
    hashes[str(path.relative_to(R))]=hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(path,'rt') as stream:rows=list(csv.DictReader(stream))
    method=path.parent.parent.name
    for row in rows:
     if row['decoder']=='threshold':continue
     for key,val in expected[row['crop_id']].items():assert int(row[key])==val,(ds,seed,cond,method,key)
     assert int(row['decoded_count_error_max'])==0
     assert int(row['exact'])<=int(row['mixed_cells'])-int(row['nll_infinite_cells'])
    for orient in sorted({r['orientation'] for r in rows}):
     group=[r for r in rows if r['orientation']==orient and r['decoder']=='marginal'];assert len(group)==len(ids)
     total=lambda key:sum(int(r[key]) for r in group)
     m=total('mixed_cells');c=m-total('nll_infinite_cells');ex=total('exact')
     results.append(dict(dataset=ds,seed=seed,condition=cond,method=method,orientation=orient,mixed_cells=m,mixed_correct_counts=c,exact=ex,count_all=100*total('count_correct')/total('cells'),count_mixed=100*c/m,EMR=100*ex/m,EMR_correct=100*ex/c if c else None))
   checks.append(dict(dataset=ds,seed=seed,condition=cond,tiles=len(ids),mixed_cells=int(mixed.sum()),mixed_correct_counts=int((mixed&correct).sum())))
means=[]
for ds,cond,method,orient in sorted({tuple(r[k] for k in ['dataset','condition','method','orientation']) for r in results}):
 rows=[r for r in results if (r['dataset'],r['condition'],r['method'],r['orientation'])==(ds,cond,method,orient)];assert len(rows)==3
 means.append(dict(dataset=ds,condition=cond,method=method,orientation=orient,**{k:float(np.mean([r[k] for r in rows])) for k in ['count_all','count_mixed','EMR','EMR_correct']}))
(A/'conditional_metrics.json').write_text(json.dumps(dict(definition='Pool cells within each seed, then take the mean of the three seed-specific ratios. Exact recovery with an incorrect supplied count is impossible for count-preserving decoders. Mixed count correctness independently reproduced from labels and deterministic float32 perturbations.',seed_results=results,means=means,independent_count_checks=checks,source_hashes=hashes),indent=2)+'\n')
with (A/'conditional_metrics.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
for r in means:
 if r['method']=='agripsmnet' and r['orientation']=='eight':print(r)
print('VERIFIED',len(hashes),'raw result files',len(checks),'independent perturbation checks')
