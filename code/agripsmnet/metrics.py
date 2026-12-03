"""Pooled confusion, likelihood, calibration and structural metrics."""
import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation, label
from skimage.morphology import skeletonize


def score_crop(identity, target, prediction, probability, nll, mixed, meso_nll=None):
    y, p = np.asarray(target, bool), np.asarray(prediction, bool)
    pixels = np.repeat(np.repeat(mixed, 4, axis=0), 4, axis=1)
    tp, fp, fn = p & y, p & ~y, ~p & y
    sy, sp = skeletonize(y), skeletonize(p)
    by, bp = y & ~binary_erosion(y, border_value=0), p & ~binary_erosion(p, border_value=0)
    counts = lambda q: q.reshape(32, 4, 32, 4).sum((1, 3))
    error = int(np.abs(counts(p).astype(int) - counts(y).astype(int)).max())
    tb=y.reshape(32,4,32,4).transpose(0,2,1,3).reshape(32,32,16)
    pb=p.reshape(32,4,32,4).transpose(0,2,1,3).reshape(32,32,16)
    n=counts(y)
    row = dict(identity, mixed_blocks=int(mixed.sum()), mixed_nll_sum=float(nll[mixed].sum()),
               mixed_tp=int((tp & pixels).sum()), mixed_fp=int((fp & pixels).sum()), mixed_fn=int((fn & pixels).sum()),
               tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()), mixed_pixels=int(pixels.sum()),
               mixed_brier_sum=float(((probability.astype(np.float32)-y.astype(np.float32))**2)[pixels].sum()),
               count_error_max=error, skeleton_pred=int(sp.sum()), skeleton_true=int(sy.sum()),
               skeleton_pred_hit=int((sp & y).sum()), skeleton_true_hit=int((sy & p).sum()),
               boundary_pred=int(bp.sum()), boundary_true=int(by.sum()),
               boundary_pred_hit=int((bp & binary_dilation(by, iterations=2)).sum()),
               boundary_true_hit=int((by & binary_dilation(bp, iterations=2)).sum()),
               component_abs_error=abs(label(p, structure=np.ones((3,3)))[1]-label(y, structure=np.ones((3,3)))[1]))
    row.update(total_pixels=int(y.size),tn=int((~p & ~y).sum()),
               mixed_exact_matches=int(np.all(tb==pb,axis=-1)[mixed].sum()),
               mixed_hamming_errors=int((tb!=pb)[mixed].sum()),
               all_brier_sum=float(((probability.astype(np.float64)-y)**2).sum()))
    for name,select in [('low_1_3',(n>=1)&(n<=3)),('mid_4_12',(n>=4)&(n<=12)),('high_13_15',(n>=13)&(n<=15))]:
        a,b=pb[select],tb[select]
        row.update({name+'_blocks':int(select.sum()),name+'_tp':int((a&b).sum()),
                    name+'_fp':int((a&~b).sum()),name+'_fn':int((~a&b).sum())})
    if meso_nll is not None:
        row['meso_nll_sum'] = float(meso_nll.sum())
    return row


def aggregate(rows):
    if not rows:
        raise ValueError('No observations to aggregate')
    total = lambda key: sum(r[key] for r in rows)
    ratio = lambda a, b: float(a / b) if b else 1.
    harmonic = lambda a, b: 2*a*b/(a+b) if a+b else 0.
    n, pixels = total('mixed_blocks'), total('mixed_pixels')
    mtp, mfp, mfn = (total(k) for k in ('mixed_tp', 'mixed_fp', 'mixed_fn'))
    tp, fp, fn = (total(k) for k in ('tp', 'fp', 'fn'))
    result = dict(crops=len(rows), mixed_blocks=n, mixed_NLL=total('mixed_nll_sum')/n if n else None,
                  mixed_IoU=ratio(mtp, mtp+mfp+mfn), mixed_F1=ratio(2*mtp, 2*mtp+mfp+mfn),
                  overall_IoU=ratio(tp, tp+fp+fn), mixed_Brier=total('mixed_brier_sum')/pixels if pixels else None,
                  count_error_max=max(r['count_error_max'] for r in rows),
                  clDice=harmonic(ratio(total('skeleton_pred_hit'), total('skeleton_pred')), ratio(total('skeleton_true_hit'), total('skeleton_true'))),
                  boundary_F1_2px=harmonic(ratio(total('boundary_pred_hit'), total('boundary_pred')), ratio(total('boundary_true_hit'), total('boundary_true'))),
                  component_MAE_per_crop=total('component_abs_error')/len(rows))
    result.update(overall_F1=ratio(2*tp,2*tp+fp+fn),overall_accuracy=(tp+total('tn'))/total('total_pixels'),
                  overall_Brier=total('all_brier_sum')/total('total_pixels'),
                  mixed_exact_match_ratio=total('mixed_exact_matches')/n if n else None,
                  mixed_hamming_loss=total('mixed_hamming_errors')/(16*n) if n else None)
    for name in ['low_1_3','mid_4_12','high_13_15']:
        inter=total(name+'_tp');union=inter+total(name+'_fp')+total(name+'_fn')
        result[name+'_blocks']=total(name+'_blocks')
        result[name+'_IoU']=inter/union if union else None
    if 'meso_nll_sum' in rows[0]:
        result['meso_NLL'] = total('meso_nll_sum')/n if n else None
        result['conditional_fine_NLL'] = result['mixed_NLL']-result['meso_NLL'] if n else None
    return result


def summarize(rows):
    return dict(pooled=aggregate(rows), per_region={name: aggregate([r for r in rows if r['region']==name])
                for name in sorted({r['region'] for r in rows})})
