"""Sizes, lengths, label balance and value range of an official pickle.   python3 dataset_facts.py <pickle> <name>"""
import pickle,sys,numpy as np
p,n=sys.argv[1:3]; d=pickle.load(open(p,'rb'))
for s in ('train','valid','test'):
    q=d[s]; T=np.asarray(q['text']); V=np.asarray(q['vision']); y=np.asarray(q['labels']).reshape(len(T),-1)[:,0].astype(float)
    k=np.array([t.sum()!=0 for t in T]); nz=np.abs(T).sum(-1)>0; L=T.shape[1]-nz.argmax(1)
    V0=np.nan_to_num(V[k][:, :]); tv=np.abs(V0).sum(-1)
    print(n,s,'n',len(T),'kept',int(k.sum()),'T',T.shape,'V',V.shape,'len mean %.1f min %d max %d'%(L[k].mean(),L[k].min(),L[k].max()),'pos>0 %.3f pos>=0 %.3f zero %.3f'%((y[k]>0).mean(),(y[k]>=0).mean(),(y[k]==0).mean()),'V-allzero samples',int((tv.sum(1)==0).sum()),'last frame V zero %.3f'%(tv[:,-1]==0).mean(),'V max %.0f nan/inf %d'%(np.abs(V0).max(),int((~np.isfinite(V)).sum())),flush=True)
