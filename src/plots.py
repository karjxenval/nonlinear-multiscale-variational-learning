from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def save(fig,path): fig.tight_layout(); fig.savefig(path,bbox_inches='tight'); plt.close(fig)
def plot_scaling(df,path,xcol='eps',inverse=True):
    fig,ax=plt.subplots(figsize=(7.2,4.8)); x=1/df[xcol] if inverse else df[xcol]
    for m,l in [('residual_mean','Strong residual'),('squared_mean','Squared strong loss'),('energy_mean','Variational energy')]: ax.loglog(x,df[m],marker='o',label=l)
    ax.set_xlabel(r'$1/\varepsilon$' if inverse else r'$N$'); ax.set_ylabel('Empirical Rademacher complexity'); ax.grid(True,which='both',alpha=.25); ax.legend(); save(fig,path)
def plot_collapse(df,path):
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    for m,l in [('residual_normalized',r'$\varepsilon\sqrt{N}\,\widehat{\mathfrak{R}}$'),('squared_normalized',r'$\varepsilon^2\sqrt{N}\,\widehat{\mathfrak{R}}$'),('energy_normalized',r'$\sqrt{N}\,\widehat{\mathfrak{R}}$')]:
        g=df.groupby('eps')[m].mean().reset_index(); ax.semilogx(1/g.eps,g[m],marker='o',label=l)
    ax.set_xlabel(r'$1/\varepsilon$'); ax.set_ylabel('Normalized complexity'); ax.grid(True,which='both',alpha=.25); ax.legend(); save(fig,path)
def plot_dimension(df,path):
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    for ga,g in df.groupby('gamma'):
        ax.plot(g.dimension,g.residual_slope,marker='o',label=fr'residual, $\gamma={ga:g}$'); ax.plot(g.dimension,g.squared_slope,marker='s',ls='--',label=fr'squared, $\gamma={ga:g}$')
    ax.axhline(1); ax.axhline(2); ax.set_xlabel('Dimension'); ax.set_ylabel(r'Fitted slope vs. $\log(1/\varepsilon)$'); ax.grid(True,alpha=.25); ax.legend(ncol=2,fontsize=8); save(fig,path)
def plot_concentration(df,path):
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    for e,g in df.groupby('eps'): ax.semilogy(g.N,np.maximum(g.failure_probability,1e-5),marker='o',label=fr'$\varepsilon={e:.5f}$')
    ax.set_xlabel(r'$N$'); ax.set_ylabel('Empirical lower-tail probability'); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8); save(fig,path)
def plot_certificate(df,path):
    fig,ax=plt.subplots(figsize=(5.4,5))
    for c,g in df.groupby('state_class'): ax.loglog(g.energy_error,g.gap,'o',label=c)
    vals=np.r_[df.energy_error.values,df.gap.values]; pos=vals[vals>0]; lo=max(pos.min()*.7,1e-12); hi=vals.max()*1.3; ax.loglog([lo,hi],[lo,hi],'--',label='equality')
    ax.set_xlabel('Energy error'); ax.set_ylabel('Primal-dual gap'); ax.grid(True,which='both',alpha=.25); ax.legend(); save(fig,path)
def plot_state(df,path):
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    for (m,c),g in df.groupby(['m','state_class']): g=g.sort_values('eps'); ax.loglog(1/g.eps,g.h1_error_sq,marker='o',label=f'{c}, m={m}')
    ax.set_xlabel(r'$1/\varepsilon$'); ax.set_ylabel(r'$H^1$ error squared'); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8); save(fig,path)
