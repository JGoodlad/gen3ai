"""How far the filter pulls a critic toward 0.5 (PREREG §6.1): on C's own recorded evaluation games at 40M to 60M (value per decision,
3,065 games against its snapshots, reweighted to equal wins and losses), GAE at lambda 0.8, keep the top K by |advantage|, retrain the value
of each state on the kept rows' outcomes, repeat to the fixed point. A SIZING: greedy evaluation games, a table instead of a network."""
import json,glob,numpy as np,sys
M='/home/goodlad/dev/gen3ai/models/'
G=[]
for s in (5101,5102,5110):
    for d in glob.glob(M+f'rb_b1c_s{s}/eval_traces/step_*'):
        st=int(d.split('_')[-1])
        if not 40e6<=st<60e6: continue
        for f in glob.glob(d+'/sentinel_*/*_states.npz'):
            n=f.split('/')[-1]
            y={'win':1.,'loss':0.,'draw':.5}[n.split('_')[0]]
            z=np.load(f);ok=z['has_state']==1
            v=z['values'][ok].astype(float)
            if len(v)>1: G.append((v,y))
Y=np.array([y for _,y in G]);print(len(G),'games',[(k,int((Y==k).sum())) for k in(0,.5,1)])
G=[g for g in G if g[1]!=.5];Y=np.array([y for _,y in G])
wg=np.where(Y==1,.5/(Y==1).mean(),.5/(Y==0).mean())
def adv(v,y,lam=.8):
    nxt=np.append(v[1:],y);d=nxt-v;a=np.zeros_like(v);g=0
    for i in range(len(v)-1,-1,-1): g=d[i]+lam*g;a[i]=g
    return a
W=np.concatenate([np.full(len(v),w) for (v,_),w in zip(G,wg)])
YY=np.concatenate([np.full(len(v),y) for v,y in G]);V0=np.concatenate([v for v,_ in G])
idx=np.cumsum([0]+[len(v) for v,_ in G])
def wq(x,w,q):
    o=np.argsort(x);c=np.cumsum(w[o]);return x[o][np.searchsorted(c,q*c[-1])]
edges=np.linspace(0,1,21)[1:-1];b0=np.digitize(V0,edges)
base=np.array([np.average(YY[b0==k],weights=W[b0==k]) for k in range(20)])
def kept(V,K):
    A=np.concatenate([adv(V[idx[i]:idx[i+1]],G[i][1]) for i in range(len(G))])
    z=np.abs(A-np.average(A,weights=W));return z>=wq(z,W,1-K)
def slope(V,m=None):
    m=np.ones(len(V),bool) if m is None else m
    x=np.log(np.clip(V,1e-4,1-1e-4)/(1-np.clip(V,1e-4,1-1e-4)))[m];y=YY[m];w=W[m];B=np.c_[np.ones_like(x),x];c=np.array([0.,1.])
    for _ in range(40):
        p=1/(1+np.exp(-B@c));H=(B*(w*p*(1-p))[:,None]).T@B;c=c+np.linalg.solve(H,B.T@(w*(y-p)))
    return c
print('unfiltered: V bin mean, outcome');
for k in range(20): print(f'{V0[b0==k].mean():.3f} {base[k]:.3f}',end=' | ')
print('\nslope all',slope(V0))
for K in (.25,.5):
    # start from the calibrated critic (isotone by bins) and iterate toward the filtered loss's fixed point
    V=base[b0].copy()
    for it in range(60):
        m=kept(V,K)
        g=np.array([np.average(YY[m&(b0==k)],weights=W[m&(b0==k)]) if (m&(b0==k)).sum()>20 else np.nan for k in range(20)])
        if it==0: first=g.copy(); share=[(W*(m&(b0==k))).sum()/(W*(b0==k)).sum() for k in range(20)]
        g=np.where(np.isnan(g),np.array([V[b0==k].mean() for k in range(20)]),g)
        V=.7*V+.3*g[b0]
    fx=np.array([V[b0==k].mean() for k in range(20)])
    print(f'K={K}: outcome(all) | kept share | outcome on kept rows of a calibrated critic | fixed point')
    for k in range(20): print(f'  {base[k]:.3f} {share[k]:.2f} {first[k]:.3f} {fx[k]:.3f}')
    print('  slope of outcome on logit(fixed point V):',slope(V),' hi gap',[(float(np.average(YY[V>=.8],weights=W[V>=.8])-np.average(V[V>=.8],weights=W[V>=.8]))) if (V>=.8).any() else None], 'mean abs gap',float(np.average(np.abs(base[b0]-V),weights=W)))
