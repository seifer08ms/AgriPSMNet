"""Region-level calibration using spatially disjoint area observations."""
import math
import numpy as np


def calibrate_regions(rows, confidence=.9):
    if not rows or not 0 < confidence < 1:
        raise ValueError('Calibration regions and a valid confidence level are required')
    if len({r['region'] for r in rows}) != len(rows):
        raise ValueError('Each calibration region must appear exactly once')
    scores=[]
    for r in rows:
        area=float(r['support_area']);actual=float(r['reference_area']);estimate=float(r['expected_area'])
        if not area>0 or not 0<=actual<=area or not 0<=estimate<=area:
            raise ValueError('Invalid regional areas')
        scores.append(abs(actual-estimate)/area)
    rank=math.ceil((len(scores)+1)*confidence)
    if rank>len(scores):
        raise ValueError(f'{len(scores)} independent calibration regions cannot give a finite {confidence:.1%} order statistic')
    return dict(confidence=confidence,calibration_regions=[r['region'] for r in rows],
                calibration_count=len(rows),rank=rank,normalized_radius=float(np.sort(scores)[rank-1]),
                scores=scores,unit='fraction_of_observed_region_support',
                method='split_conformal_absolute_region_residual',
                dependence='arbitrary dependence within each region is retained in its total residual')


def predict_interval(estimate,support,calibration):
    if not support>0 or not 0<=estimate<=support:
        raise ValueError('Invalid expected or support area')
    radius=calibration['normalized_radius']*support
    return max(0.,estimate-radius),min(support,estimate+radius)


def evaluate_regions(rows,calibration):
    if set(calibration['calibration_regions']) & {r['region'] for r in rows}:
        raise ValueError('Calibration and evaluation regions overlap')
    detail=[]
    for r in rows:
        low,high=predict_interval(r['expected_area'],r['support_area'],calibration)
        y=r['reference_area'];alpha=1-calibration['confidence']
        interval_score=high-low+2/alpha*(low-y if y<low else y-high if y>high else 0)
        detail.append(dict(r,interval_low=low,interval_high=high,covered=bool(low<=y<=high),
                           interval_width=high-low,interval_score=interval_score))
    errors=np.asarray([r['expected_area']-r['reference_area'] for r in rows])
    truth=sum(r['reference_area'] for r in rows)
    return dict(region_count=len(rows),Area_MAE=float(np.abs(errors).mean()),
                Area_RMSE=float(np.sqrt((errors**2).mean())),
                Normalized_MAE=float(np.abs(errors).sum()/truth) if truth else None,
                Relative_Bias=float(errors.sum()/truth) if truth else None,
                reference_area=float(truth),expected_area=float(sum(r['expected_area'] for r in rows)),
                nominal_coverage=calibration['confidence'],
                Prediction_Interval_Coverage=float(np.mean([r['covered'] for r in detail])),
                Mean_Interval_Width=float(np.mean([r['interval_width'] for r in detail])),
                Mean_Interval_Score=float(np.mean([r['interval_score'] for r in detail])),
                per_region=detail)
