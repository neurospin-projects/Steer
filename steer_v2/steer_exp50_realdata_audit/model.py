import sys,os,glob,json,numpy as np,torch
R=os.getcwd(); sys.path[:0]=[R,R+'/steer_v2/exp31_real_world',R+'/steer_v2']
import train_mb_v2 as TR
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
MB=TR.MB; dev='cuda'; B='icml_outputs/jeanzay_backup/icml_v2/'
E3=B+'icml_outputs/'; ds=sys.argv[1]; torch.set_num_threads(4)
from pareto_ssl.multibench.affect_data import AffectDataset,Augment
from pareto_ssl.multibench.mosei_multitask import MoseiMultitask
def raw(sp):
    d=AffectDataset('data/multibench/humor/humor.pkl','humor',sp) if ds=='humor' else MoseiMultitask('data/multibench/mosei_multitask/mosei_multitask_data.pkl',sp)
    n=len(d); ix=np.random.default_rng(0).permutation(n)[:2048]; return [d[int(i)][0] for i in ix]
np.random.seed(0); aug=Augment(); TM=20 if ds=='humor' else 50
def pad(xs):
    o=torch.zeros(len(xs),TM,xs[0].shape[1]); 
    for i,x in enumerate(xs): o[i,:len(x)]=torch.as_tensor(x[:TM])
    return o
S={}
for sp in ('train','test'):
    X=raw(sp); L=np.array([len(x[0]) for x in X]); vz=np.array([np.abs(x[0]).sum()==0 for x in X])
    a=[aug(x) for x in X] if ds=='humor' else X; b=[aug(x) for x in X] if ds=='humor' else X
    S[sp]=dict(L=L,vz=vz,c=[pad([x[k] for x in X]) for k in (0,1)],a=[pad([x[k] for x in a]) for k in (0,1)],b=[pad([x[k] for x in b]) for k in (0,1)])
def run(e,x,wr,wu):
    out=[]
    for s in x.split(512):
        s=s.to(dev)
        if hasattr(e,'forward_mix'):
            b,l,_=s.shape; h=e.inp_proj.forward_mix(s.reshape(b*l,-1),wr,wu).reshape(b,l,40)
            for y in e.layers: h=y.forward_mix(h,wr,wu)
            out.append(h[:,-1])
        else: out.append(e._xfmr(s))
    return torch.cat(out)
def cka(X,Y):
    X=X-X.mean(0);Y=Y-Y.mean(0); return float((X.T@Y).norm()**2/((X.T@X).norm()*(Y.T@Y).norm()))
def batches(idx,bs,rng):
    idx=rng.permutation(idx); return [idx[i:i+bs] for i in range(0,len(idx)-bs+1,bs)]
def samelen(L,bs,rng):
    o=[]
    for l in np.unique(L): o+=batches(np.where(L==l)[0],bs,rng)
    return o
P={'C':(1/3,)*3,'R':(1,0,0),'U1':(0,1,0),'U2':(0,0,1)}
@torch.no_grad()
def evalm(d,plain):
    ev,et,H,_,_=TR.build(ds,dev,plain=plain)
    for m,f in ((ev,'enc_v'),(et,'enc_t')): m.load_state_dict(torch.load(f'{d}/{f}.pth',map_location=dev,weights_only=True))
    for k,h in H.items(): h.load_state_dict(torch.load(f'{d}/proj_{k}.pth',map_location=dev,weights_only=True)); h.eval()
    ev.eval(); et.eval(); r={}; N=lambda x:F.normalize(x,dim=-1); HC={}
    for sp in S:
        s=S[sp]; rng=np.random.default_rng(1); n=len(s['L']); bs=batches(np.arange(n),128,rng); b32=batches(np.arange(n),32,rng); sl=samelen(s['L'],32,rng); nz=batches(np.where(~s['vz'])[0],128,rng)
        for p,(wr,w1,w2) in (list(P.items()) if not plain else [('C',P['C'])]):
            q={}; h={}
            for vw in 'abc':
                h['v'+vw]=run(ev,s[vw][0],wr,w1); h['t'+vw]=run(et,s[vw][1],wr,w2)
            q['|h1|'],q['|h2|']=(float(h[k].norm(dim=1).median()) for k in ('vc','tc'))
            z={k+j:H[f'{k[0]}_{j}'](N(x)) for k,x in h.items() for j in 'ru'}
            CR=lambda x,y,bb: float(np.mean([float(MB.infonce_cross(x[i],y[i],0.1)) for i in bb])) if bb else None
            NT=lambda x,y,bb: float(np.mean([float(MB.nt_xent(x[i],y[i],0.1)) for i in bb]))
            q['LR']=CR(z['var'],z['tar'],bs); q['LR_indepaug']=CR(z['var'],z['tbr'],bs); q['LR_clean']=CR(z['vcr'],z['tcr'],bs)
            q['LR32']=CR(z['vcr'],z['tcr'],b32); q['LR32_samelen']=CR(z['vcr'],z['tcr'],sl)
            q['LU1']=NT(z['vau'],z['vbu'],bs); q['LU2']=NT(z['tau'],z['tbu'],bs); q['LU1_nozero']=NT(z['vau'],z['vbu'],nz); q['LU1_32']=NT(z['vau'],z['vbu'],b32); q['LU1_32_samelen']=NT(z['vau'],z['vbu'],sl)
            for m in 'vt':
                A=N(h[m+'c']); A=torch.cat([A,torch.ones(len(A),1,device=dev)],1); y=torch.tensor(s['L'],dtype=torch.float32,device=dev); k=n//2
                w=torch.linalg.lstsq(A[:k].double(),y[:k,None].double(),driver='gelsd' if False else None).solution; e=(A[k:].double()@w)[:,0]-y[k:]; q['R2len_'+m]=float(1-(e**2).mean()/y[k:].var())
            if sp=='test': HC[p]=(N(h['vc']),N(h['tc']))
            r[f'{sp}/{p}']=q
    if not plain:
        s=S['test']
        for nm,(a,b) in {'Roff':(0,1/3),'Uoff':(1/3,0),'bothoff':(0,0)}.items():
            r['cka_C_vs_'+nm]=[cka(HC['C'][i],N(run(e,s['c'][i],a,b))) for i,e in enumerate((ev,et))]
        for x,y in (('R','U1'),('R','U2'),('U1','U2')): r[f'cka_{x}_{y}']=[cka(HC[x][i],HC[y][i]) for i in (0,1)]
    return r
M={}
V=B+f'v1_ckpts/multibench/{ds}/approach5/'
for s in (42,43,44):
    M[f'V1x10|{s}']=((glob.glob(V+f'*lc025_m5_base_seed{s}') or glob.glob(V+f'ablation/*ablfull_m5_base_seed{s}'))[0],0)
    for t,a in (('E31excl','exclusive_pref'),('E31none','none_pref'),('E31plain','plain')): M[f'{t}|{s}']=(E3+f'exp31_real_world/checkpoints/{ds}/steerv2_{a}_lc0.25_seed{s}',t=='E31plain')
    for sn in (('','/snap_e010','/snap_e030') if ds=='humor' else ('','/snap_e020','/snap_e060')): M[f'E39B{sn[5:]}|{s}']=(E3+f'exp39_club_steering/checkpoints/{ds}/steerv2_exclusive_pref_lc0_e39B_seed{s}{sn}',0)
    for t,f in (('E34R','1-0-0'),('E34U1','0-1-0'),('E34U2','0-0-1')): M[f'{t}|{s}']=(E3+f'exp34_specialists/checkpoints/{ds}/steerv2_fixedC_fl{f}_lc0.25_seed{s}',0)
res={}
for k,(d,pl) in M.items():
    try: res[k]=evalm(d,pl)
    except Exception as e: print('FAIL',k,repr(e)[:200])
out=os.path.dirname(os.path.abspath(__file__))+f'/model_{ds}.json'; json.dump(res,open(out,'w'))
ar=sorted({k.split('|')[0] for k in res})
for sp in ('test','train'):
    print('##',ds,sp,'mean over seeds'); ks=list(next(iter(res.values()))['test/C'])
    print('arm pref',*ks)
    for a in ar:
        for p in P:
            rs=[res[k][f'{sp}/{p}'] for k in res if k.split('|')[0]==a and f'{sp}/{p}' in res[k]]
            if rs: print(a,p,*(f"{np.mean([r[q] for r in rs]):.2f}" if rs[0][q] is not None else '-' for q in ks))
print('## CKA test M1/M2')
for a in ar:
    rs=[v for k,v in res.items() if k.split('|')[0]==a]
    ck=[c for c in rs[0] if c.startswith('cka')]
    if ck: print(a,*(f"{c[4:]}={np.mean([r[c][0] for r in rs]):.2f}/{np.mean([r[c][1] for r in rs]):.2f}" for c in ck))
print('samelen batches',{sp:len(samelen(S[sp]['L'],32,np.random.default_rng(1))) for sp in S})
