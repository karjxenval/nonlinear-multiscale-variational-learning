from __future__ import annotations
import numpy as np


def psi(x): return x*(1.0-x)
def dpsi(x): return 1.0-2.0*x
def ddpsi(x): return -2.0*np.ones_like(x)
def a_periodic(y): return 2.0+np.sin(2.0*np.pi*y)
def da_periodic(y): return 2.0*np.pi*np.cos(2.0*np.pi*y)
def b_periodic(y): return 1.0+0.25*np.cos(2.0*np.pi*y)
def db_periodic(y): return -0.5*np.pi*np.sin(2.0*np.pi*y)
def log_cosh(z): return np.logaddexp(z,-z)-np.log(2.0)
def sech2(z):
    t=np.tanh(z); return 1.0-t*t

def phi_product(x): return np.prod(psi(x),axis=1)

def grad_phi_product(x):
    n,d=x.shape; p=psi(x); dp=dpsi(x); out=np.empty((n,d))
    for j in range(d):
        out[:,j]=dp[:,j] if d==1 else dp[:,j]*np.prod(np.delete(p,j,axis=1),axis=1)
    return out

def diag_hess_phi_product(x):
    n,d=x.shape; p=psi(x); out=np.empty((n,d))
    for j in range(d):
        out[:,j]=-2.0 if d==1 else -2.0*np.prod(np.delete(p,j,axis=1),axis=1)
    return out

def strong_residual_nd(x,eps,c,gamma=0.0):
    if x.ndim!=2: raise ValueError('x must have shape (N,d)')
    y=np.mod(x/eps,1.0); v=c*phi_product(x); gv=c*grad_phi_product(x); hv=c*diag_hess_phi_product(x)
    a=a_periodic(y); da=da_periodic(y); b=b_periodic(y); db=db_periodic(y)
    H=np.sum(da*gv+gamma*db*np.tanh(gv),axis=1)
    Axi=a+gamma*b*sech2(gv)
    slow=np.sum(Axi*hv,axis=1)
    return -(H/eps)-slow+v+v**3

def energy_integrand_nd(x,eps,c,gamma=0.0):
    y=np.mod(x/eps,1.0); v=c*phi_product(x); gv=c*grad_phi_product(x)
    a=a_periodic(y); b=b_periodic(y)
    return np.sum(0.5*a*gv**2+gamma*b*log_cosh(gv),axis=1)+0.5*v**2+0.25*v**4

def linear_energy_coefficients_1d(x,eps):
    y=np.mod(x/eps,1.0)
    A=0.5*a_periodic(y)*dpsi(x)**2+0.5*psi(x)**2
    B=0.25*psi(x)**4
    return A,B

def theoretical_constants_linear_1d(kappa=1.0):
    theta=2.0*np.pi**2*kappa**2/3.0; mu=theta/8.0
    b_kappa=6.0*kappa+0.25*kappa+kappa**3/64.0
    U=(2.0*np.pi*kappa+b_kappa)**2
    return {'theta':theta,'mu':mu,'residual_constant':np.sqrt(mu)/4.0,
            'squared_constant':mu/(4.0*np.sqrt(2.0)),'U_star':U}
