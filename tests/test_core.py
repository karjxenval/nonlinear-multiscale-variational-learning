import numpy as np
from src.models import strong_residual_nd,energy_integrand_nd,theoretical_constants_linear_1d
from src.pde1d import cubic_reaction_conjugate

def test_residual_odd():
    X=np.random.default_rng(1).random((64,3)); assert np.max(np.abs(strong_residual_nd(X,1/16,.7,.8)+strong_residual_nd(X,1/16,-.7,.8)))<1e-10

def test_energy_even():
    X=np.random.default_rng(2).random((64,2)); assert np.max(np.abs(energy_integrand_nd(X,1/8,.9,.8)-energy_integrand_nd(X,1/8,-.9,.8)))<1e-12

def test_conjugate_identity():
    r=np.linspace(-5,5,101); d=np.sqrt(.25*r*r+1/27); s=np.cbrt(.5*r+d)+np.cbrt(.5*r-d); G=.5*s*s+.25*s**4; assert np.max(np.abs(G+cubic_reaction_conjugate(r)-r*s))<1e-10

def test_constants():
    c=theoretical_constants_linear_1d(); assert c['mu']>0 and c['residual_constant']>0 and c['squared_constant']>0
