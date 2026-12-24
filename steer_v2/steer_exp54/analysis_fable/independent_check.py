import sys,os,json,numpy as np,torch
P=os.getcwd(); sys.path[:0]=[P+'/steer_v2/steer_exp50',P+'/steer_v2/exp47b_bottleneck']
import eval50 as V; W=V.W
from joblib import Parallel,delayed
if __name__=='__main__':
    c=sys.argv[1]; dev='cuda'; m,cfg=W.load(P+f'/icml_outputs/jeanzay/checkpoints/steer_exp50_{c}_s42','final',dev)
    recs=json.load(open(W.DATA+'/metadata.json')); n,v=W.N_TRAIN,W.N_TEST; sp={'train':recs[:n],'val':recs[n:n+v],'test':recs[n+v:n+2*v],'heldout':json.load(open(W.DATA+'/metadata_heldout.json'))}
    lab={f:{s:np.array([r[f] for r in rr]) for s,rr in sp.items()} for f in('R','U1','U2')}
    X={s:[torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA,rr,k),batch_size=250,num_workers=6))) for k in('M1_path','M2_path')] for s,rr in sp.items()}
    jobs=[];info=[]
    with torch.no_grad():
        for h,u,pts in (('h1','U1',{'C':V.PTS['C'],'U1':V.PTS['U1'],'R':V.PTS['R']}),('h2','U2',{'C':V.PTS['C'],'U2':V.PTS['U2'],'R':V.PTS['R']})):
            for p,l in pts.items():
                Z={s:torch.nn.functional.normalize(W.M42.feats(m,x,l,dev)[h].double(),dim=1) for s,x in X.items()}
                mu=Z['train'].mean(0); ev,E=torch.linalg.eigh((Z['train']-mu).T@(Z['train']-mu)/n); E=E.flip(1); ev=ev.flip(0)
                H=Z['heldout']; y=torch.as_tensor(lab['R']['heldout'],device=dev); mm=H.mean(0); B=sum((y==k).double().mean()*((H[y==k].mean(0)-mm)**2).sum() for k in y.unique()); info.append((h,p,'shape linear between share',round(float(B/((H-mm)**2).sum(1).mean()),4),'top1 / top8 variance',round(float(ev[0]/ev.sum()),3),round(float(ev[:8].sum()/ev.sum()),3)))
                g=torch.Generator(dev).manual_seed(3); nz={s:z+.05*torch.randn(z.shape,generator=g,device=dev,dtype=z.dtype) for s,z in Z.items()}
                q={'first8':{s:(z-mu)@E[:,:8] for s,z in Z.items()},'after16':{s:(z-mu)@E[:,16:] for s,z in Z.items()},'noise.05':nz}
                for nm,d in q.items():
                    d={s:z.cpu().numpy() for s,z in d.items()}
                    for f in ('R',u): jobs+=[((h,p,nm,f,k),k,d['train'],d['val'],{'x':{t:d[t] for t in('heldout','test')}},lab[f]) for k in('linear','mlp')]
    r=dict(zip([j[0] for j in jobs],Parallel(n_jobs=20)(delayed(V.fit_job)(*j[1:]) for j in jobs)))
    for i in info: print(c,*i)
    val=lambda x:x if isinstance(x,float) else np.mean(x)
    for (h,p,nm,f,k) in r:
        if k=='linear': print(c,h,'at',p,nm,f,'/'.join(f"{100*val(r[(h,p,nm,f,kk)]['x']['heldout']):.0f}" for kk in('linear','mlp')),'['+'/'.join(f"{100*val(r[(h,p,nm,f,kk)]['x']['test']):.0f}" for kk in('linear','mlp'))+']')
