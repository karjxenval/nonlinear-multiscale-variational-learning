from __future__ import annotations
import numpy as np
from scipy import stats

def summarize(v):
    v=np.asarray(v,float); mean=float(v.mean()); sd=float(v.std(ddof=1)) if len(v)>1 else 0.0; se=sd/np.sqrt(max(len(v),1))
    return {'mean':mean,'sd':sd,'se':se,'ci_low':mean-1.96*se,'ci_high':mean+1.96*se}

def loglog_slope(x,y):
    f=stats.linregress(np.log(np.asarray(x,float)),np.log(np.asarray(y,float)))
    return {'slope':float(f.slope),'intercept':float(f.intercept),'r2':float(f.rvalue**2),'stderr':float(f.stderr)}

def bootstrap_slope(x,mat,n_boot,rng):
    n=mat.shape[0]; s=[]
    for _ in range(n_boot):
        idx=rng.integers(0,n,size=n); s.append(loglog_slope(x,mat[idx].mean(axis=0))['slope'])
    s=np.asarray(s); return {'boot_low':float(np.quantile(s,.025)),'boot_high':float(np.quantile(s,.975)),'boot_mean':float(s.mean())}
