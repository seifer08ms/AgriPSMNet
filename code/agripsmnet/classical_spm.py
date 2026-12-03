"""Independent implementations of pixel swapping and L2 spatial regularization."""
import math
import numpy as np
from numba import njit
from scipy.interpolate import UnivariateSpline


@njit(cache=True,nogil=True)
def random_allocation(counts,seed):
    np.random.seed(seed)
    h,w=counts.shape
    image=np.zeros((h*4,w*4),dtype=np.uint8)
    for r in range(h):
        for c in range(w):
            order=np.random.permutation(16)
            for i in order[:counts[r,c]]:
                image[r*4+i//4,c*4+i%4]=1
    return image


@njit(cache=True,nogil=True)
def _pixel_swapping(counts,seed,iterations,decay):
    image=random_allocation(counts,seed)
    h,w=image.shape
    swaps=np.zeros(iterations,dtype=np.int64)
    for iteration in range(iterations):
        changed=0
        for r in range(counts.shape[0]):
            for c in range(counts.shape[1]):
                if counts[r,c]==0 or counts[r,c]==16:continue
                minimum=1e30;maximum=-1e30;on_r=on_c=off_r=off_c=0
                for dr in range(4):
                    for dc in range(4):
                        row,col=r*4+dr,c*4+dc;attraction=0.
                        for dy in range(-1,2):
                            for dx in range(-1,2):
                                if dy==0 and dx==0:continue
                                yy,xx=row+dy,col+dx
                                if 0<=yy<h and 0<=xx<w:
                                    attraction+=math.exp(-math.sqrt(dy*dy+dx*dx)/decay)*image[yy,xx]
                        if image[row,col] and attraction<minimum:
                            minimum=attraction;on_r,on_c=row,col
                        elif not image[row,col] and attraction>maximum:
                            maximum=attraction;off_r,off_c=row,col
                if minimum<maximum:
                    image[on_r,on_c]=0;image[off_r,off_c]=1;changed+=1
        swaps[iteration]=changed
        if changed==0:return image,swaps[:iteration+1]
    return image,swaps


def pixel_swapping(counts,seed=17,iterations=50,decay=5.):
    """Atkinson (2005), Eqs. 2–6; eight neighbours and a=5."""
    counts=np.asarray(counts)
    if counts.ndim!=2 or not np.issubdtype(counts.dtype,np.integer) or ((counts<0)|(counts>16)).any():
        raise ValueError('Pixel swapping requires integer 4x4 counts')
    image,swaps=_pixel_swapping(counts.astype('int64'),int(seed),int(iterations),float(decay))
    observed=image.reshape(*[counts.shape[0],4,counts.shape[1],4]).sum((1,3))
    if not np.array_equal(observed,counts):raise AssertionError('Pixel-swapping count conservation failed')
    return image,dict(iterations=len(swaps),swaps=swaps.tolist(),decay=decay,window=3)


@njit(cache=True,nogil=True)
def objective_components(image,fraction,radius,kappa):
    h,w=image.shape;counts=np.zeros(fraction.shape,dtype=np.int64)
    regularizer=0.
    for row in range(h):
        for col in range(w):
            counts[row//4,col//4]+=int(image[row,col])
            for dy in range(-radius,radius+1):
                for dx in range(-radius,radius+1):
                    if dy==0 and dx==0:continue
                    yy,xx=row+dy,col+dx
                    if 0<=yy<h and 0<=xx<w and image[row,col]!=image[yy,xx]:
                        regularizer+=(dy*dy+dx*dx)**(-kappa/2)
    fidelity=2.*np.sum((counts/16.-fraction)**2)
    return fidelity,regularizer


@njit(cache=True,nogil=True)
def _l2_anneal(fraction,weight,seed,iterations,radius,kappa,temperature,cooling):
    counts=np.floor(fraction*16+.5).astype(np.int64)
    image=random_allocation(counts,seed)
    np.random.seed(seed+991)
    h,w=image.shape
    fidelity,regularizer=objective_components(image,fraction,radius,kappa)
    energy=fidelity+weight*regularizer;best_energy=energy;best=image.copy()
    quiet=0;completed=0
    for iteration in range(iterations):
        changed=0
        for row in range(h):
            for col in range(w):
                current=int(image[row,col]);new=1-current;delta=new-current
                r,c=row//4,col//4
                residual=counts[r,c]/16.-fraction[r,c]
                d_fidelity=2.*((residual+delta/16.)**2-residual**2)
                d_regularizer=0.
                for dy in range(-radius,radius+1):
                    for dx in range(-radius,radius+1):
                        if dy==0 and dx==0:continue
                        yy,xx=row+dy,col+dx
                        if 0<=yy<h and 0<=xx<w:
                            neighbour=int(image[yy,xx])
                            # Eq. 7 includes both directed occurrences of a pair.
                            d_regularizer+=2.*(dy*dy+dx*dx)**(-kappa/2)*((new!=neighbour)-(current!=neighbour))
                d_energy=d_fidelity+weight*d_regularizer
                if d_energy<=0 or np.random.random()<math.exp(-d_energy/max(temperature,1e-15)):
                    image[row,col]=new;counts[r,c]+=delta;energy+=d_energy;changed+=1
        completed=iteration+1
        if energy<best_energy:
            best_energy=energy;best=image.copy()
        quiet=quiet+1 if changed<h*w*.001 else 0
        if quiet>=3:break
        temperature*=cooling
    fidelity,regularizer=objective_components(best,fraction,radius,kappa)
    return best,fidelity,regularizer,completed


def l2_regularization(fraction,seed=17,weights=None,iterations=120,window=5,kappa=1.,
                      temperature=.01,cooling=.95):
    """Ling et al. (2014), L2 fidelity, inverse-distance Potts term and SA.

    The binary two-class fidelity includes both complementary fractions.
    Regularization weight is selected by a cubic L-curve without labels.
    """
    fraction=np.asarray(fraction,dtype=np.float64)
    if fraction.ndim!=2 or not np.isfinite(fraction).all() or ((fraction<0)|(fraction>1)).any():
        raise ValueError('Expected a finite fraction image in [0,1]')
    if window<3 or window%2==0:raise ValueError('An odd neighbourhood window is required')
    weights=np.asarray(weights if weights is not None else np.logspace(-4,-1,9),dtype=np.float64)
    if (weights<=0).any() or not np.all(np.diff(weights)>0):raise ValueError('L-curve weights must increase')
    if np.all(fraction==0) or np.all(fraction==1):
        image=np.full((fraction.shape[0]*4,fraction.shape[1]*4),int(fraction[0,0]),dtype='uint8')
        return image,dict(weight=float(weights[0]),iterations=0,selection='constant_pure_input',candidates=[])
    candidates=[];images=[]
    for weight in weights:
        image,d,r,completed=_l2_anneal(fraction,float(weight),int(seed),int(iterations),window//2,
                                      float(kappa),float(temperature),float(cooling))
        candidates.append(dict(weight=float(weight),fidelity=float(d),regularizer=float(r),iterations=completed));images.append(image)
    valid=np.array([i for i,c in enumerate(candidates) if c['fidelity']>0 and c['regularizer']>0],dtype=int)
    if len(valid)>=4:
        t=np.log(weights[valid]);dx=np.log([candidates[i]['fidelity'] for i in valid]);dy=np.log([candidates[i]['regularizer'] for i in valid])
        sx=UnivariateSpline(t,dx,k=3,s=.05*len(t));sy=UnivariateSpline(t,dy,k=3,s=.05*len(t))
        grid=np.linspace(t[1],t[-2],301)
        x1,x2=sx.derivative(1)(grid),sx.derivative(2)(grid)
        y1,y2=sy.derivative(1)(grid),sy.derivative(2)(grid)
        curvature=np.abs(x1*y2-y1*x2)/np.maximum((x1*x1+y1*y1)**1.5,1e-15)
        corner=grid[int(curvature.argmax())]
        selected=int(valid[np.abs(t-corner).argmin()]);selection='cubic_L_curve_maximum_curvature'
    else:
        selected=0;selection='degenerate_L_curve_smallest_weight'
    record=dict(candidates=candidates,selection=selection,window=window,kappa=kappa,
                initial_temperature=temperature,cooling=cooling,**candidates[selected])
    return images[selected],record
