"""Proper categorical scores and expected agricultural fraction errors."""
import numpy as np


def score_counts(probability, reference, confidence=.9):
    q=np.asarray(probability,dtype=np.float64)
    n=np.asarray(reference)
    if q.shape!=n.shape+(17,) or not np.issubdtype(n.dtype,np.integer):
        raise ValueError('Expected categorical probabilities and integer reference counts')
    if not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(-1),1,atol=1e-6):
        raise ValueError('Count probabilities must be normalized and finite')
    if (n<0).any() or (n>16).any() or not 0<confidence<1:
        raise ValueError('Invalid count or confidence')
    expected=(q*np.arange(17)).sum(-1)
    error=(expected-n)/16
    cdf=q.cumsum(-1)
    crps=((cdf[...,:16]-(np.arange(16)>=n[...,None]))**2).sum(-1)
    selected=np.take_along_axis(q,n[...,None],axis=-1)[...,0]
    alpha=1-confidence
    low=np.minimum((cdf<alpha/2).sum(-1),16)
    high=np.minimum((cdf<1-alpha/2).sum(-1),16)
    return dict(cells=n.size,fraction_abs_error_sum=float(np.abs(error).sum()),
                fraction_squared_error_sum=float((error**2).sum()),fraction_error_sum=float(error.sum()),
                count_NLL_sum=float(-np.log(np.maximum(selected,np.finfo(np.float64).tiny)).sum()),
                count_CRPS_sum=float(crps.sum()),count_interval_hits=int(((n>=low)&(n<=high)).sum()),
                count_interval_width_sum=int((high-low).sum()),nominal_coverage=confidence,
                expected_agricultural_pixels=float(expected.sum()),reference_agricultural_pixels=int(n.sum()),
                modal_agricultural_pixels=int(q.argmax(-1).sum()))


def aggregate_counts(rows):
    if not rows:raise ValueError('No count observations')
    total=lambda name:sum(r[name] for r in rows)
    n=total('cells')
    return dict(cells=n,Fraction_MAE=total('fraction_abs_error_sum')/n,
                Fraction_RMSE=float(np.sqrt(total('fraction_squared_error_sum')/n)),
                Fraction_Bias=total('fraction_error_sum')/n,Count_NLL=total('count_NLL_sum')/n,
                Count_CRPS=total('count_CRPS_sum')/n,Count_Interval_Coverage=total('count_interval_hits')/n,
                Count_Interval_Mean_Width=total('count_interval_width_sum')/n,
                nominal_coverage=rows[0]['nominal_coverage'])
