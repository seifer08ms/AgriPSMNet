"""Strict agricultural boundary and cross-cell seam evaluation."""
import numpy as np
from scipy.ndimage import binary_erosion,binary_dilation
from .metrics import aggregate


def score_structural(y,p,mixed):
    y,p=np.asarray(y,bool),np.asarray(p,bool)
    result={}
    for name,mask in [('all',np.ones_like(mixed,dtype=bool)),('mixed',mixed)]:
        tx=[];px=[]
        for axis in [0,1]:
            yy=y if axis==1 else y.T;pp=p if axis==1 else p.T;mm=mask if axis==1 else mask.T
            k=np.arange(4,128,4)
            choose=np.repeat(mm[:,:-1]|mm[:,1:],4,axis=0)
            truth=(yy[:,k-1]^yy[:,k])[choose];pred=(pp[:,k-1]^pp[:,k])[choose]
            tx.append(truth);px.append(pred)
        t=np.concatenate(tx);q=np.concatenate(px)
        result.update({f'seam_{name}_edges':len(t),f'seam_{name}_errors':int((t!=q).sum()),
                       f'seam_{name}_tp':int((t&q).sum()),f'seam_{name}_fp':int((~t&q).sum()),
                       f'seam_{name}_fn':int((t&~q).sum())})
    by=y & ~binary_erosion(y,border_value=0);bp=p & ~binary_erosion(p,border_value=0)
    result.update(strict_boundary_true=int(by.sum()),strict_boundary_pred=int(bp.sum()))
    for tol in [0,1]:
        dy=by if tol==0 else binary_dilation(by,iterations=tol)
        dp=bp if tol==0 else binary_dilation(bp,iterations=tol)
        result[f'strict_boundary_{tol}_pred_hit']=int((bp&dy).sum())
        result[f'strict_boundary_{tol}_true_hit']=int((by&dp).sum())
    return result


def summarize(rows):
    out=aggregate(rows)
    out['predictive_block_NLL']=out.pop('mixed_NLL')
    total=lambda k:sum(r[k] for r in rows)
    for name in ['all','mixed']:
        n=total(f'seam_{name}_edges');tp=total(f'seam_{name}_tp');fp=total(f'seam_{name}_fp');fn=total(f'seam_{name}_fn')
        out[f'seam_{name}_error']=total(f'seam_{name}_errors')/n if n else None
        out[f'seam_{name}_F1']=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
        out[f'seam_{name}_edges']=n
        out[f'seam_{name}_confusion']=dict(tp=tp,fp=fp,fn=fn,tn=n-tp-fp-fn)
    for tol in [0,1]:
        npred=total('strict_boundary_pred');ntrue=total('strict_boundary_true')
        pr=total(f'strict_boundary_{tol}_pred_hit')/npred if npred else 1.
        re=total(f'strict_boundary_{tol}_true_hit')/ntrue if ntrue else 1.
        out[f'boundary_F1_{tol}px']=2*pr*re/(pr+re) if pr+re else 0.
    return out
