from __future__ import annotations
import numpy as np

def _signs(rng,rows,n): return rng.choice(np.array([-1.0,1.0]),size=(rows,n))

def symmetric_two_point_complexity(values,n_signs,rng,chunk_size=512):
    n=values.size; total=0.0; done=0
    while done<n_signs:
        r=min(chunk_size,n_signs-done); total+=np.abs(_signs(rng,r,n)@values).sum(); done+=r
    return total/(n_signs*n)

def zero_two_point_complexity(values,n_signs,rng,chunk_size=512):
    n=values.size; total=0.0; done=0
    while done<n_signs:
        r=min(chunk_size,n_signs-done); total+=np.abs(_signs(rng,r,n)@values).sum(); done+=r
    return 0.5*total/(n_signs*n)

def finite_class_complexity(values,n_signs,rng,chunk_size=256):
    n=values.shape[0]; total=0.0; done=0
    while done<n_signs:
        r=min(chunk_size,n_signs-done); total+=np.max((_signs(rng,r,n)@values)/n,axis=1).sum(); done+=r
    return total/n_signs

def exact_polynomial_energy_complexity(A,B,kappa,n_signs,rng,chunk_size=512):
    n=A.size; tmax=kappa**2; total=0.0; done=0
    while done<n_signs:
        r=min(chunk_size,n_signs-done); S=_signs(rng,r,n); aa=(S@A)/n; bb=(S@B)/n
        best=np.maximum(0.0,aa*tmax+bb*tmax**2)
        mask=np.abs(bb)>1e-15; tc=np.zeros(r); tc[mask]=-aa[mask]/(2.0*bb[mask])
        valid=mask&(tc>0.0)&(tc<tmax); qc=aa*tc+bb*tc**2; best[valid]=np.maximum(best[valid],qc[valid])
        total+=best.sum(); done+=r
    return total/n_signs
