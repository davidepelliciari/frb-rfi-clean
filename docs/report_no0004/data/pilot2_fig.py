import pandas as pd, numpy as np, glob, matplotlib, matplotlib.ticker; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S='/tmp/claude-0/-home-user-frb-rfi-clean/06c7fb73-51de-5614-bd02-c1c74f1c6417/scratchpad'
OUT='/home/user/frb-rfi-clean/docs/report_no0004/fig/pipeline/'
m=pd.read_csv(f'{S}/pilot_an/real/matched_r01.csv'); n=pd.read_csv(f'{S}/pilot_an/noise/matched_r01.csv')
def wilson(k,N,z=1.0):
    p=k/N; d=1+z*z/N; c=(p+z*z/(2*N))/d; h=z*np.sqrt(p*(1-p)/N+z*z/(4*N*N))/d; return c-h,c+h
series=[('solo rumore, orig',n,'orig','0.55','--','o'),('solo rumore, step 4',n,'step4','0.2','--','s'),
        ('dati, originale',m,'orig','#d62728','-','o'),('dati, step 1',m,'step1','#ff7f0e','-','v'),
        ('dati, step 3',m,'step3','#2ca02c','-','^'),('dati, step 4',m,'step4','#1f77b4','-','s')]
def xval(g,scan): 
    return g.snr_expected if scan=='A' else g.dm
for scan,xl,fn,logx in (('A','S/N iniettato','pilot2_scan_A.png',False),('D','DM','pilot2_scan_D.png',True)):
    fig,ax=plt.subplots(1,2,figsize=(12,4.3))
    for i,(lab,df,st,col,ls,mk) in enumerate(series):
        g=df[(df.scan==scan)&(df.step==st)].copy(); g['x']=xval(g,scan)
        t=g.groupby('x').agg(k=('detected','sum'),N=('detected','size')).reset_index()
        lo,hi=wilson(t.k,t.N); off=(i-2.5)*(0.06 if scan=='A' else 0.012)
        x=t.x*(10**off) if logx else t.x+off*3
        ax[0].errorbar(x,t.k/t.N,yerr=[t.k/t.N-lo,hi-t.k/t.N],color=col,ls=ls,marker=mk,ms=5,capsize=2,lw=1.3,label=lab)
        d=g[g.detected==1]; r=(d.snr_found/d.snr_expected).groupby(d.x).median()
        xr=r.index*(10**off) if logx else r.index+off*3
        ax[1].plot(xr,r.values,color=col,ls=ls,marker=mk,ms=5,lw=1.3,label=lab)
    for a in ax:
        a.set_xlabel(xl); a.grid(alpha=0.3)
        if logx: a.set_xscale('log'); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xticks([30,50,75,100,150,250,400,700]); a.set_xticklabels(['30','50','75','100','150','250','400','700'])
    ax[0].set_ylabel('completezza (S/N>8)'); ax[0].set_ylim(-0.03,1.05)
    ax[1].set_ylabel('S/N Heimdall / S/N atteso (rivelati)'); ax[1].axhline(1,color='k',lw=0.6)
    ax[0].legend(fontsize=8,loc='lower right' if scan=='A' else 'center right')
    ttl={'A':'Scansione A: w = 1 ms, DM 250','D':'Scansione D: w = 1 ms, S/N 20'}[scan]
    fig.suptitle(f'Pilota (300 s, Medicina) — {ttl}',fontsize=11); plt.tight_layout(); plt.savefig(OUT+fn,dpi=150); plt.close()
# false far by width class
def far(c,truth):
    k=4.148808e3*(1/1382.25**2-1/1446.25**2); near=np.zeros(len(c),bool)
    for _,b in truth.iterrows(): near|=(c.stime>b.toa_s-0.5)&(c.stime<b.toa_s+0.5+k*b.dm*1.5)
    return c[~near]
truth=pd.read_csv(f'{S}/pilot1/plan/plan.csv'); truth=truth[truth.realization==1]
runs=[('rumore\norig',f'{S}/pilot2/rnoise_full/orig'),('rumore\nstep 4',f'{S}/pilot2/rnoise_full/step4'),('dati\norig',f'{S}/pilot1/r01/orig'),('dati\nstep 1',f'{S}/pilot1/r01/step1'),('dati\nstep 2',f'{S}/pilot1/r01/step2'),('dati\nstep 3',f'{S}/pilot1/r01/step3'),('dati\nstep 4 v1',f'{S}/pilot_s4old/r01_s4/step4'),('dati\nstep 4',f'{S}/pilot2/r01_s4/step4')]
cls=[('≤ 2 ms (≤2^7)',0,7),('4–16 ms (2^8–2^10)',8,10),('33 ms (2^11)',11,11),('65–131 ms (2^12–2^13)',12,13)]
cols=['#9467bd','#17becf','#bcbd22','#7f7f7f']
fig,ax=plt.subplots(figsize=(9,4)); bottom=np.zeros(len(runs))
vals=[]
for lab,d in runs:
    c=pd.read_csv(glob.glob(d+'/**/*_all_candidates.csv',recursive=True)[0]); f=far(c,truth); vals.append([((f.width>=a)&(f.width<=b)).sum() for _,a,b in cls])
vals=np.array(vals)
for j,(cl,_,_) in enumerate(cls):
    ax.bar(range(len(runs)),vals[:,j],bottom=bottom,color=cols[j],label=cl); bottom+=vals[:,j]
for i,t in enumerate(bottom): ax.text(i,t+1,str(int(t)),ha='center',fontsize=9)
ax.set_xticks(range(len(runs))); ax.set_xticklabels([r[0] for r in runs],fontsize=9); ax.set_ylabel('falsi candidati lontani (300 s)')
ax.legend(title='boxcar (campioni da 16 µs)',fontsize=8,title_fontsize=8); ax.set_title('Pilota: falsi candidati lontani per larghezza del boxcar',fontsize=11)
plt.tight_layout(); plt.savefig(OUT+'pilot2_false.png',dpi=150)
print(vals)
