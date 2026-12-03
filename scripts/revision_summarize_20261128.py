"""Recompute every available reviewer experiment from per-crop sufficient statistics."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,math,itertools
import numpy as np
R=Path(__file__).resolve().parents[1];O=R/'runs/reviewer_experiments_20261128';A=R/'audit/reviewer_experiments_20261128';OUT=R/'release/reviewer_revision_20261128/experiments';OUT.mkdir(parents=True,exist_ok=True)
KEYS=['tp','fp','fn','exact','mixed_cells','edge_tp','edge_fp','edge_fn','nll_finite_sum','nll_infinite_cells','count_abs_error','count_correct','cells']
METRICS=['IoU','F1','EMR','TEF1','NLL','count_MAE','count_accuracy']
def metric(v):
 tp,fp,fn,em,n,et,ef,en,ll,inf,ce,cc,cs=np.moveaxis(v,-1,0)
 def div(a,b):return np.divide(a,b,out=np.full(np.broadcast_shapes(a.shape,b.shape),np.nan),where=b!=0)
 return dict(IoU=div(tp,tp+fp+fn),F1=div(2*tp,2*tp+fp+fn),EMR=div(em,n),TEF1=div(2*et,2*et+ef+en),NLL=np.where(inf>0,np.inf,div(ll,n)),count_MAE=div(ce,cs),count_accuracy=div(cc,cs))
def read(path):
 with gzip.open(path,'rt') as f:rows=list(csv.DictReader(f))
 groups=defaultdict(list)
 for r in rows:groups[(r['condition'],r['orientation'],r['decoder'])].append(r)
 return groups

def main():
 records=[];panels={};checks=[];geographic=[];fraction=[]
 for file in sorted(O.rglob('per_crop.csv.gz')):
  done=file.with_name('done.json')
  if not done.exists():continue
  parts=file.relative_to(O).parts
  if parts[0]=='mechanisms':
   if parts[1]!='evaluation':continue
   variant,ds,seed,model,condition=parts[2:7];model='remove_'+variant
  else:
   ds,seed,model,condition=parts[:4]
  seed=int(seed.removeprefix('seed_'));summary=json.loads(file.with_name('summary.json').read_text())
  for (cond,orient,decoder),rows in read(file).items():
   assert len({r['crop_id'] for r in rows})==len(rows)
   arr=np.array([[float(r[k]) for k in KEYS] for r in rows]);calc=metric(arr.sum(0));stored=summary['/'.join([cond,orient,decoder])]['pooled']
   applicable=model not in ['hard','ps_srm','l2_srm'] and decoder not in ['threshold','original','fixed_count']
   for k in METRICS:
    if k=='NLL' and not applicable:continue
    v=calc[k];sv=stored[k]
    if np.isinf(v):assert stored['NLL_is_infinite']
    elif np.isnan(v):assert sv is None
    else:assert abs(v-sv)<1e-10,(file,k,v,sv)
   key=(ds,model,cond,orient,decoder)
   panels.setdefault(key,{})[seed]=(rows,arr)
   group_id=lambda r:r['region'].split('_')[0] if ds=='ai4' else r['region']
   for region in sorted({group_id(r) for r in rows}):
    sel=[group_id(r)==region for r in rows];v=arr[sel].sum(0);mm=metric(v)
    geographic.append(dict(dataset=ds,method=model,condition=cond,orientation=orient,decoder=decoder,seed=seed,region=region,crops=sum(sel),mixed_cells=int(v[4]),**{k:float(z) if np.isfinite(z) and (k!='NLL' or applicable) else None for k,z in mm.items()}))
   if model=='agripsmnet' and orient=='eight' and decoder=='marginal':
    cells=sum(int(r['cells']) for r in rows)
    fraction.append(dict(dataset=ds,condition=cond,seed=seed,realized_fraction_bias=sum(float(r['fraction_error_sum']) for r in rows)/cells,realized_fraction_RMSE=math.sqrt(sum(float(r['fraction_squared_error_sum']) for r in rows)/cells),infeasible_rate=stored['infeasible_rate']))
   records.append(dict(dataset=ds,method=model,condition=cond,orientation=orient,decoder=decoder,seed=seed,**{k:None if k=='NLL' and not applicable else (float(v) if np.isfinite(v) else ('infinite' if np.isinf(v) else None)) for k,v in calc.items()},NLL_applicable=applicable,infeasible_rate=stored['infeasible_rate'] if applicable else None))
 aggregates=[]
 for key,seeds in panels.items():
  if set(seeds)!={17,42,73}:continue
  m=[metric(seeds[s][1].sum(0)) for s in [17,42,73]]
  row=dict(zip(['dataset','method','condition','orientation','decoder'],key))
  for k in METRICS:
   vals=np.array([v[k] for v in m]);available=np.isfinite(vals).all() and not (k=='NLL' and key[4] in ['threshold','original','fixed_count']);row[k+'_mean']=float(vals.mean()) if available else None;row[k+'_SD']=float(vals.std(ddof=1)) if available else None
  aggregates.append(row)
 # Within-model decoder and orientation contrasts, and retrained removal vs original.
 contrasts=[]
 leave_one_out=[]
 comparisons=[]
 for ds in ['dynamic','ai4','fbp','fbp_confirmation']:
  base=(ds,'agripsmnet','clean','eight','marginal')
  comparisons.extend([(base,(ds,'agripsmnet','clean','eight','MAP'),'MAP_minus_marginal'),(base,(ds,'agripsmnet','clean','single','marginal'),'single_minus_eight')])
  for variant in ['no_unary','fixed_scale','uniform_gate']:comparisons.append((base,(ds,'remove_'+variant,'clean','eight','marginal'),variant+'_minus_full'))
  for model in ['jia_mfunet','jia_mfunet_noise','gan_srm','lwganet','d2ls','buildformer','unetformer','segformer','pyramidmamba','hard','ps_srm','l2_srm']:
   for orientation in (['single'] if model in ['hard','ps_srm','l2_srm'] else ['single','eight']):
    decoder='fixed_count' if model in ['hard','ps_srm','l2_srm'] else 'marginal'
    comparisons.append((base,(ds,model,'clean',orientation,decoder),model+'_'+orientation+'_minus_full'))
 for base,alt,name in comparisons:
  if base not in panels or alt not in panels or set(panels[base])!={17,42,73} or set(panels[alt])!={17,42,73}:continue
  group_id=lambda r:r['region'].split('_')[0] if base[0]=='ai4' else r['region']
  regions=sorted({group_id(r) for r in panels[base][17][0] if int(r['mixed_cells'])>0});tensors=[]
  for key in [base,alt]:
   arr=[]
   for seed in [17,42,73]:
    rows,values=panels[key][seed];refrows=panels[base][seed][0];assert [r['crop_id'] for r in rows]==[r['crop_id'] for r in refrows]
    arr.append([values[[group_id(r)==g for r in rows]].sum(0) for g in regions])
   tensors.append(np.array(arr))
  n=len(regions)
  if n<=4:draws=np.array(list(itertools.product(range(n),repeat=n)))
  else:draws=np.random.default_rng(20261128).integers(n,size=(10000,n))
  v=[]
  for a in tensors:
   samples=a[:,draws,:].sum(2);v.append(metric(samples))
  for k in ['IoU','EMR','TEF1','NLL']:
   if k=='NLL' and alt[1] in ['hard','ps_srm','l2_srm']:continue
   diff=(v[1][k]-v[0][k]).mean(0);lo,hi=np.quantile(diff,[.025,.975]);point=(metric(tensors[1].sum(1))[k]-metric(tensors[0].sum(1))[k]).mean()
   contrasts.append(dict(dataset=base[0],contrast=name,metric=k,estimate=float(point),lower=float(lo),upper=float(hi),supported_groups=n,resamples=len(draws)))
   if name=='jia_mfunet_eight_minus_full':
    for removed,region in enumerate(regions):
     aa=[a[:,[i for i in range(n) if i!=removed],:].sum(1) for a in tensors]
     difference=(metric(aa[1])[k]-metric(aa[0])[k]).mean()
     leave_one_out.append(dict(dataset=base[0],contrast=name,metric=k,excluded_group=region,estimate=float(difference)))

 for filename,rows in [('seed_metrics.csv',records),('three_seed_metrics.csv',aggregates),('paired_intervals.csv',contrasts),('geographic_metrics.csv',geographic),('realized_fraction_errors.csv',fraction),('matched_leave_one_group_out.csv',leave_one_out)]:
  if rows:
   with (OUT/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 gate=[]
 for ds in ['dynamic','ai4','fbp','fbp_confirmation']:
  paths=[O/ds/f'seed_{s}/agripsmnet/clean/done.json' for s in [17,42,73]]
  if not all(p.exists() for p in paths):continue
  gs=[json.loads(p.read_text())['gate'] for p in paths];means=np.array([g['mean'] for g in gs]);sd=np.array([g['SD'] for g in gs])
  for i,expert in enumerate(gs[0]['experts']):gate.append(dict(dataset=ds,expert=expert,mean=float(means[:,i].mean()),between_seed_SD=float(means[:,i].std(ddof=1)),mean_within_cell_SD=float(sd[:,i].mean())))
 if gate:
  with (OUT/'gate_weights.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=gate[0]);w.writeheader();w.writerows(gate)
 (A/'summary_verification.json').write_text(json.dumps(dict(seed_conditions=len(records),complete_three_seed_conditions=len(aggregates),paired_intervals=len(contrasts),independent_recomputation_passed=True),indent=2))
 print('VERIFIED',len(records),len(aggregates),len(contrasts))
if __name__=='__main__':main()
