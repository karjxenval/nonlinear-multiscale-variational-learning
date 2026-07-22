from __future__ import annotations
import argparse,json,platform,sys,time
from pathlib import Path
import numpy as np, pandas as pd
import scipy, matplotlib
from src.models import strong_residual_nd,linear_energy_coefficients_1d,theoretical_constants_linear_1d
from src.rademacher import symmetric_two_point_complexity,zero_two_point_complexity,exact_polynomial_energy_complexity
from src.stats import summarize,loglog_slope,bootstrap_slope
from src.plots import plot_scaling,plot_collapse,plot_dimension,plot_concentration,plot_certificate,plot_state
from src.pde1d import HarmonicCorrector,solve_reference
from src.learning1d import sine_features,enriched_sine_features,flux_features,optimize_energy,optimize_dual,evaluate_gap

def cfg(path): return json.load(open(path,encoding='utf-8'))
def dirs(root):
    d={'root':Path(root),'raw':Path(root)/'raw','figures':Path(root)/'figures','tables':Path(root)/'tables'}
    [p.mkdir(parents=True,exist_ok=True) for p in d.values()]; return d

def eps_scaling(C,D,rng):
    ev=np.array(C['epsilon_values']); N=C['epsilon_scaling_N']; reps=C['sample_replicates']; ns=C['rademacher_signs']; kap=C['kappa']; nb=C['bootstrap_replicates']
    mats={k:np.empty((reps,len(ev))) for k in ['residual','squared','energy']}; rows=[]
    for r in range(reps):
        x=rng.random(N); X=x[:,None]
        for j,e in enumerate(ev):
            h=strong_residual_nd(X,e,kap,0); A,B=linear_energy_coefficients_1d(x,e)
            mats['residual'][r,j]=symmetric_two_point_complexity(h,ns,rng); mats['squared'][r,j]=zero_two_point_complexity(h*h,ns,rng); mats['energy'][r,j]=exact_polynomial_energy_complexity(A,B,kap,ns,rng)
            rows.append({'replicate':r,'eps':e,'N':N,**{k:mats[k][r,j] for k in mats}})
    pd.DataFrame(rows).to_csv(D['raw']/'epsilon_scaling_raw.csv',index=False)
    sr=[]
    for j,e in enumerate(ev):
        q={k:summarize(mats[k][:,j]) for k in mats}; sr.append({'eps':e,'N':N,**{f'{k}_mean':q[k]['mean'] for k in q},**{f'{k}_ci_low':q[k]['ci_low'] for k in q},**{f'{k}_ci_high':q[k]['ci_high'] for k in q}})
    sdf=pd.DataFrame(sr); sdf.to_csv(D['raw']/'epsilon_scaling_summary.csv',index=False); plot_scaling(sdf,D['figures']/'fig_epsilon_scaling.pdf')
    fits={}
    for k,m in mats.items(): fits[k]={**loglog_slope(1/ev,m.mean(0)),**bootstrap_slope(1/ev,m,nb,rng)}
    json.dump(fits,open(D['tables']/'epsilon_slopes.json','w'),indent=2)
    tc=theoretical_constants_linear_1d(kap); lr=[]
    for j,e in enumerate(ev):
        rb=tc['residual_constant']/(e*np.sqrt(N)); sb=tc['squared_constant']/(e*e*np.sqrt(N)); lr.append({'eps':e,'empirical_residual':mats['residual'][:,j].mean(),'theorem_residual_lower':rb,'residual_ratio':mats['residual'][:,j].mean()/rb,'empirical_squared':mats['squared'][:,j].mean(),'theorem_squared_lower':sb,'squared_ratio':mats['squared'][:,j].mean()/sb})
    pd.DataFrame(lr).to_csv(D['tables']/'theorem_lower_bound_ratios.csv',index=False); return fits

def n_scaling(C,D,rng):
    Nv=np.array(C['N_values']); e=C['N_scaling_eps']; reps=C['sample_replicates']; ns=C['rademacher_signs']; kap=C['kappa']; nb=C['bootstrap_replicates']
    mats={k:np.empty((reps,len(Nv))) for k in ['residual','squared','energy']}; rows=[]
    for r in range(reps):
        for j,N in enumerate(Nv):
            x=rng.random(int(N)); h=strong_residual_nd(x[:,None],e,kap,0); A,B=linear_energy_coefficients_1d(x,e)
            mats['residual'][r,j]=symmetric_two_point_complexity(h,ns,rng); mats['squared'][r,j]=zero_two_point_complexity(h*h,ns,rng); mats['energy'][r,j]=exact_polynomial_energy_complexity(A,B,kap,ns,rng)
            rows.append({'replicate':r,'eps':e,'N':int(N),**{k:mats[k][r,j] for k in mats}})
    pd.DataFrame(rows).to_csv(D['raw']/'N_scaling_raw.csv',index=False)
    sdf=pd.DataFrame([{'N':int(N),'eps':e,**{f'{k}_mean':mats[k][:,j].mean() for k in mats}} for j,N in enumerate(Nv)]); sdf.to_csv(D['raw']/'N_scaling_summary.csv',index=False); plot_scaling(sdf,D['figures']/'fig_N_scaling.pdf',xcol='N',inverse=False)
    fits={k:{**loglog_slope(Nv,m.mean(0)),**bootstrap_slope(Nv,m,nb,rng)} for k,m in mats.items()}; json.dump(fits,open(D['tables']/'N_slopes.json','w'),indent=2); return fits

def collapse(C,D,rng):
    rows=[]; kap=C['kappa']
    for e in C['collapse_epsilon_values']:
      for N in C['collapse_N_values']:
       vals=[[],[],[]]
       for _ in range(C['collapse_replicates']):
        x=rng.random(N); h=strong_residual_nd(x[:,None],e,kap,0); A,B=linear_energy_coefficients_1d(x,e)
        vals[0].append(symmetric_two_point_complexity(h,C['collapse_signs'],rng)); vals[1].append(zero_two_point_complexity(h*h,C['collapse_signs'],rng)); vals[2].append(exact_polynomial_energy_complexity(A,B,kap,C['collapse_signs'],rng))
       rr,ss,ee=map(np.mean,vals); rows.append({'eps':e,'N':N,'residual':rr,'squared':ss,'energy':ee,'residual_normalized':e*np.sqrt(N)*rr,'squared_normalized':e*e*np.sqrt(N)*ss,'energy_normalized':np.sqrt(N)*ee})
    df=pd.DataFrame(rows); df.to_csv(D['raw']/'collapse.csv',index=False); plot_collapse(df,D['figures']/'fig_normalized_collapse.pdf')
    st={c:{'mean':float(df[c].mean()),'coefficient_of_variation':float(df[c].std(ddof=1)/df[c].mean())} for c in ['residual_normalized','squared_normalized','energy_normalized']}; json.dump(st,open(D['tables']/'collapse_stats.json','w'),indent=2)

def dimension(C,D,rng):
    raw=[]; sl=[]; ev=np.array(C['dimension_epsilon_values']); kap=C['kappa']
    for ga in C['nonlinear_gammas']:
     for d in C['dimensions']:
      R=np.empty((C['dimension_replicates'],len(ev))); S=np.empty_like(R)
      for r in range(C['dimension_replicates']):
       X=rng.random((C['dimension_N'],d))
       for j,e in enumerate(ev):
        h=strong_residual_nd(X,e,kap,ga); R[r,j]=symmetric_two_point_complexity(h,C['dimension_signs'],rng); S[r,j]=zero_two_point_complexity(h*h,C['dimension_signs'],rng); raw.append({'gamma':ga,'dimension':d,'replicate':r,'eps':e,'residual':R[r,j],'squared':S[r,j]})
      rf=loglog_slope(1/ev,R.mean(0)); sf=loglog_slope(1/ev,S.mean(0)); sl.append({'gamma':ga,'dimension':d,'residual_slope':rf['slope'],'residual_r2':rf['r2'],'squared_slope':sf['slope'],'squared_r2':sf['r2']})
    pd.DataFrame(raw).to_csv(D['raw']/'dimension_nonlinearity_raw.csv',index=False); df=pd.DataFrame(sl); df.to_csv(D['tables']/'dimension_nonlinearity_slopes.csv',index=False); plot_dimension(df,D['figures']/'fig_dimension_nonlinearity_slopes.pdf')

def concentration(C,D,rng):
    rows=[]; q=C['population_quadrature_points']; grid=(np.arange(q)+.5)/q; kap=C['kappa']
    for e in C['concentration_epsilon_values']:
      h=strong_residual_nd(grid[:,None],e,kap,0); pop=float(np.mean((e*h)**2))
      for N in C['concentration_N_values']:
       fail=0
       for _ in range(C['concentration_trials']):
        x=rng.random(N); d=strong_residual_nd(x[:,None],e,kap,0); fail+=np.mean((e*d)**2)<.5*pop
       rows.append({'eps':e,'N':N,'population_mass':pop,'failure_probability':fail/C['concentration_trials'],'trials':C['concentration_trials']})
    df=pd.DataFrame(rows); df.to_csv(D['raw']/'concentration.csv',index=False); plot_concentration(df,D['figures']/'fig_concentration.pdf')

def certificate(C,D,rng):
    corr=HarmonicCorrector(C['corrector_grid_size']); q=C['certificate_quadrature_points']; x=(np.arange(q)+.5)/q; rows=[]; f=C['pde_forcing']
    for e in C['pde_epsilon_values']:
      ref=solve_reference(e,f,C['reference_grid_cells'])
      for m in C['pde_widths']:
       w,dw=flux_features(x,max(m,4)); ga=optimize_dual(w,dw,x,e,f)
       z,dz,_=sine_features(x,m); be=optimize_energy(z,dz,x,e,f); rows.append({'eps':e,'m':m,'state_class':'coefficient-blind',**evaluate_gap(be,ga,z,dz,w,dw,x,e,f,ref)})
       z,dz=enriched_sine_features(x,m,e,corr); be=optimize_energy(z,dz,x,e,f); rows.append({'eps':e,'m':m,'state_class':'corrector-enriched',**evaluate_gap(be,ga,z,dz,w,dw,x,e,f,ref)})
    df=pd.DataFrame(rows); df.to_csv(D['raw']/'primal_dual_certificate.csv',index=False); plot_certificate(df,D['figures']/'fig_primal_dual_certificate.pdf'); plot_state(df,D['figures']/'fig_state_approximation.pdf')
    audit={'minimum_certificate_margin':float(df.certificate_margin.min()),'minimum_gap_over_energy':float(df.gap_over_energy.min()),'maximum_gap_over_energy':float(df.gap_over_energy.max())}; json.dump(audit,open(D['tables']/'certificate_audit.json','w'),indent=2)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/quick.json'); p.add_argument('--output',default='outputs'); a=p.parse_args(); C=cfg(a.config); D=dirs(a.output); rng=np.random.default_rng(C['seed']); t=time.time(); res={}
    for e in C['experiments']:
      print('Running',e,flush=True)
      if e=='epsilon_scaling': res['epsilon_slopes']=eps_scaling(C,D,rng)
      elif e=='N_scaling': res['N_slopes']=n_scaling(C,D,rng)
      elif e=='collapse': collapse(C,D,rng)
      elif e=='dimension_nonlinearity': dimension(C,D,rng)
      elif e=='concentration': concentration(C,D,rng)
      elif e=='primal_dual_certificate': certificate(C,D,rng)
      else: raise ValueError(e)
    manifest={'config':C,'python':sys.version,'platform':platform.platform(),'dependencies':{'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__},'elapsed_seconds':time.time()-t,'results':res}; json.dump(manifest,open(D['root']/'manifest.json','w'),indent=2); print('Done:',D['root'].resolve())
if __name__=='__main__': main()
