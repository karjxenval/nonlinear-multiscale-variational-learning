from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .models import a_periodic
from .pde1d import cubic_reaction_conjugate

def sine_features(x,m):
    j=np.arange(1,m+1,dtype=float)[None,:]; xx=x[:,None]; z=np.sin(np.pi*xx*j); dz=np.pi*j*np.cos(np.pi*xx*j); ddz=-(np.pi*j)**2*z
    return z,dz,ddz

def cutoff(x,eps):
    eta=np.ones_like(x); de=np.zeros_like(x); dist=np.minimum(x,1-x); eta[dist<=eps]=0
    tr=(dist>eps)&(dist<2*eps); s=(dist[tr]-eps)/eps; eta[tr]=3*s**2-2*s**3; mag=(6*s-6*s**2)/eps; de[tr]=np.where(x[tr]<=.5,1,-1)*mag
    return eta,de

def enriched_sine_features(x,m,eps,corrector):
    z0,dz0,ddz0=sine_features(x,m); eta,de=cutoff(x,eps); c=corrector.chi(x/eps); dc=corrector.dchi(x/eps)
    z=z0+eps*eta[:,None]*c[:,None]*dz0
    dz=dz0+eps*de[:,None]*c[:,None]*dz0+eta[:,None]*dc[:,None]*dz0+eps*eta[:,None]*c[:,None]*ddz0
    return z,dz

def energy_and_gradient(beta,z,dz,x,eps,f):
    v=z@beta; dv=dz@beta; a=a_periodic(np.mod(x/eps,1.0)); val=np.mean(.5*a*dv**2+.25*v**4+.5*v**2-f*v)
    grad=np.mean((a*dv)[:,None]*dz+(v**3+v-f)[:,None]*z,axis=0); return float(val),grad

def optimize_energy(z,dz,x,eps,f,beta0=None):
    if beta0 is None: beta0=np.zeros(z.shape[1])
    res=minimize(lambda b:energy_and_gradient(b,z,dz,x,eps,f),beta0,jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-10,'maxiter':4000})
    if not res.success and np.linalg.norm(res.jac)>1e-6: raise RuntimeError(res.message)
    return np.asarray(res.x)

def flux_features(x,n_harmonics):
    """Constant plus sine/cosine harmonics; divergence is represented exactly."""
    C=[np.ones_like(x)]; D=[np.zeros_like(x)]
    for j in range(1,n_harmonics+1):
        C.extend([np.cos(j*np.pi*x),np.sin(j*np.pi*x)])
        D.extend([-j*np.pi*np.sin(j*np.pi*x),j*np.pi*np.cos(j*np.pi*x)])
    return np.column_stack(C),np.column_stack(D)

def dual_and_gradient(gamma,w,dw,x,eps,f):
    p=w@gamma; dp=dw@gamma; a=a_periodic(np.mod(x/eps,1.0)); r=f+dp; disc=np.sqrt(.25*r**2+1/27); s=np.cbrt(.5*r+disc)+np.cbrt(.5*r-disc)
    val=np.mean(.5*p**2/a+cubic_reaction_conjugate(r)); grad=np.mean((p/a)[:,None]*w+s[:,None]*dw,axis=0); return float(val),grad

def optimize_dual(w,dw,x,eps,f):
    res=minimize(lambda g:dual_and_gradient(g,w,dw,x,eps,f),np.zeros(w.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-10,'maxiter':4000})
    if not res.success and np.linalg.norm(res.jac)>1e-6: raise RuntimeError(res.message)
    return np.asarray(res.x)

def evaluate_state(beta,z,dz,x,eps,f,ref):
    v=z@beta; dv=dz@beta; u=ref.u_at(x); du=ref.grad_at(x); a=a_periodic(np.mod(x/eps,1.0))
    Jv=np.mean(.5*a*dv**2+.25*v**4+.5*v**2-f*v); Ju=np.mean(.5*a*du**2+.25*u**4+.5*u**2-f*u)
    return {'Jv':float(Jv),'Ju':float(Ju),'energy_error':float(Jv-Ju),'h1_error_sq':float(np.mean((v-u)**2+(dv-du)**2))}

def evaluate_gap(beta,gamma,z,dz,w,dw,x,eps,f,ref):
    s=evaluate_state(beta,z,dz,x,eps,f,ref); dual,_=dual_and_gradient(gamma,w,dw,x,eps,f); gap=s['Jv']+dual
    return {**s,'dual_value':float(dual),'gap':float(gap),'certificate_margin':float(gap-s['energy_error']),'gap_over_energy':float(gap/max(s['energy_error'],1e-14))}
