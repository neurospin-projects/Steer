import sys,os,glob,numpy as np,torch,torch.nn.functional as F
R=os.getcwd(); sys.path[:0]=[R,R+'/steer_v2/exp31_real_world',R+'/steer_v2']; ds=sys.argv[1]
import train_mb_v2 as TR; MB=TR.MB; dev='cuda'; torch.set_num_threads(4)
from torch.nn.utils.rnn import pad_sequence as ps
from pareto_ssl.multibench.affect_data import AffectDataset,Augment
from pareto_ssl.multibench.mosei_multitask import MoseiMultitask
get=lambda sp: AffectDataset('data/multibench/humor/humor.pkl','humor',sp) if ds=='humor' else MoseiMultitask('data/multibench/mosei_multitask/mosei_multitask_data.pkl',sp)
E3='icml_outputs/jeanzay_backup/icml_v2/icml_outputs/'
def wd(e,xs,a,b):
    x=ps([torch.as_tensor(np.asarray(t)).float() for t in xs],batch_first=True).to(dev); n,l,_=x.shape; h=e.inp_proj.forward_mix(x.reshape(n*l,-1),a,b).reshape(n,l,40)
    for y in e.layers: h=y.forward_mix(h,a,b)
    return F.normalize(h[:,-1],dim=-1)
P={'C':(1/3,)*3,'R':(1.,0.,0.),'U1':(0.,1.,0.),'U2':(0.,0.,1.)}
D={}
for sp in ('valid','test'):
    d=get(sp); X=[d[i][0] for i in range(len(d))]; D[sp]=X
    L=np.array([len(x[0]) for x in X]); print(ds,sp,'n',len(X),'same length in both modalities',all(len(x[0])==len(x[1]) for x in X),'share at max length',round(float((L==L.max()).mean()),3),'distinct lengths',len(set(L)),flush=True)
X=D['test']; L=np.array([len(x[0]) for x in X]); rng=np.random.default_rng(7); n=len(X)
same=np.arange(n)
for l in np.unique(L):
    i=np.where(L==l)[0]
    if len(i)>1: i=rng.permutation(i); same[i]=np.roll(i,1)
other=np.roll(rng.permutation(n),1); order=rng.permutation(n); bs=[order[i:i+128] for i in range(0,n-127,128)]; np.random.seed(3); aug=Augment()
for tag in ('exp39_club_steering/checkpoints/%s/steerv2_exclusive_pref_lc0_e39B_seed%d','exp31_real_world/checkpoints/%s/steerv2_exclusive_pref_lc0.25_seed%d'):
  out={}
  for seed in (42,43,44):
    p=E3+tag%(ds,seed); ev,et,H,_,_=TR.build(ds,dev,plain=False)
    for m,f in ((ev,'enc_v'),(et,'enc_t')): m.load_state_dict(torch.load(f'{p}/{f}.pth',map_location=dev,weights_only=True)); m.eval()
    for k,h in H.items(): h.load_state_dict(torch.load(f'{p}/proj_{k}.pth',map_location=dev,weights_only=True)); h.eval()
    with torch.no_grad():
        r={k:[] for k in ('true partner','same-length stranger','random stranger')}
        for b in bs:
            v=H['v_r'](wd(ev,[X[i][0] for i in b],1.,0.))
            for k,q in zip(r,(b,same[b],other[b])): r[k].append(float(MB.infonce_cross(v,H['t_r'](wd(et,[X[i][1] for i in q],1.,0.)),0.1)))
        for k in r: out.setdefault('L_R clean, '+k,[]).append(np.mean(r[k]))
        Q=D['valid']; m=len(Q); 
        for nm,o in (('file order',np.arange(m)),('shuffled',np.random.default_rng(5).permutation(m))):
            for u,e,key,j in (('U1',ev,'v_u',0),('U2',et,'t_u',1)):
                ls={}
                for pr in ('C',u):
                    np.random.seed(11); z=[]
                    w=P[pr]
                    for i in range(0,m-127,128):
                        xs=[Q[t] for t in o[i:i+128]]; A=[aug(x) if ds=='humor' else x for x in xs]; B=[aug(x) if ds=='humor' else x for x in xs]
                        z.append(float(MB.nt_xent(H[key](wd(e,[x[j] for x in A],w[0],w[1+j])),H[key](wd(e,[x[j] for x in B],w[0],w[1+j])),0.1)))
                    ls[pr]=np.mean(z)
                out.setdefault(f'gain of own vertex on L_{u}, {nm}',[]).append(ls['C']-ls[u]); out.setdefault(f'L_{u} at C, {nm}',[]).append(ls['C'])
  print('\n',ds,tag.split('/')[0]); [print('  ',k,'mean %.3f'%np.mean(v),np.round(v,3)) for k,v in out.items()]
