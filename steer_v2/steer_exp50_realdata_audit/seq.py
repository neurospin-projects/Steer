import sys; src=open(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/model.py').read().split("S={}\n")[0]; exec(src)
import pickle
src2=open(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/model.py').read(); exec("def run"+src2.split("def run")[1].split("def cka")[0]); P={'C':(1/3,)*3,'R':(1,0,0),'U1':(0,1,0),'U2':(0,0,1)}
ds_=ds; hum=ds=='humor'
np.random.seed(12345)
if hum:
    from pareto_ssl.multibench.affect_data import AffectSSLDataset
    d=AffectSSLDataset('data/multibench/humor/humor.pkl','humor','valid')
else: d=MoseiMultitask('data/multibench/mosei_multitask/mosei_multitask_data.pkl','valid',ssl=True)
X=[d[i] for i in range(len(d))]; n=len(X); a=[pad([x[0][k] for x in X]) for k in (0,1)]; b=[pad([x[1][k] for x in X]) for k in (0,1)]
raw_=d.data if hum else d.d; ids=[str(np.ravel(x)[0]) for x in raw_['id']]; print('ids',ids[:6]); vid=[i.split('[')[0] if '[' in i else i for i in ids]
print('same id prefix within sequential batch: mean share of batch from own video', np.mean([np.mean([v==w for w in vid[s:s+128]]) for s in range(0,n-127,128) for v in vid[s:s+128]]).round(3),'n videos',len(set(vid)),'of',n)
seq=[np.arange(s,s+128) for s in range(0,n-127,128)]; rng=np.random.default_rng(0); shf=[p[s:s+128] for p in (rng.permutation(n) for _ in range(5)) for s in range(0,n-127,128)]
@torch.no_grad()
def go(dd):
    ev,et,H,_,_=TR.build(ds,dev)
    for m,f in ((ev,'enc_v'),(et,'enc_t')): m.load_state_dict(torch.load(f'{dd}/{f}.pth',map_location=dev,weights_only=True)); m.eval()
    for k,h in H.items(): h.load_state_dict(torch.load(f'{dd}/proj_{k}.pth',map_location=dev,weights_only=True)); h.eval()
    N=lambda x:F.normalize(x,dim=-1); o={}
    for p,(wr,w1,w2) in P.items():
        va,vb=(N(run(ev,x[0],wr,w1)) for x in (a,b)); ta,tb=(N(run(et,x[1],wr,w2)) for x in (a,b))
        for nm,bb in (('seq',seq),('shuf',shf)):
            m=lambda f:float(np.mean([float(f(i)) for i in bb]))
            zr,zt=H['v_r'](va),H['t_r'](ta); u,ub=H['v_u'](va),H['v_u'](vb); w,wb=H['t_u'](ta),H['t_u'](tb)
            o[nm,p]=(m(lambda i:MB.infonce_cross(zr[i],zt[i],.1)),m(lambda i:MB.nt_xent(u[i],ub[i],.1)),m(lambda i:MB.nt_xent(w[i],wb[i],.1)))
    return o
V=B+f'v1_ckpts/multibench/{ds}/approach5/'
A={'V1x10':lambda s:(glob.glob(V+f'*lc025_m5_base_seed{s}') or glob.glob(V+f'ablation/*ablfull_m5_base_seed{s}'))[0],'E31excl':lambda s:E3+f'exp31_real_world/checkpoints/{ds}/steerv2_exclusive_pref_lc0.25_seed{s}','E31none':lambda s:E3+f'exp31_real_world/checkpoints/{ds}/steerv2_none_pref_lc0.25_seed{s}','E39B':lambda s:E3+f'exp39_club_steering/checkpoints/{ds}/steerv2_exclusive_pref_lc0_e39B_seed{s}'}
for k,f in A.items():
    r=[go(f(s)) for s in (42,43,44)]
    for nm in ('seq','shuf'):
        g=[[x[nm,'C'][j]-x[nm,own][j] for x in r] for j,own in enumerate(('R','U1','U2'))]
        print(ds,k,nm,'C L_R/U1/U2',np.mean([x[nm,'C'] for x in r],0).round(3),'gain at own vertex per seed',*(f"{t}:{np.round(q,3).tolist()}" for t,q in zip(('R','U1','U2'),g)),flush=True)
