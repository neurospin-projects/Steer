import sys,numpy as np,pickle,os
sys.path.insert(0,os.getcwd())
from pareto_ssl.multibench.affect_data import AffectDataset
from pareto_ssl.multibench.mosei_multitask import MoseiMultitask
import collections
from sklearn.linear_model import LogisticRegression; from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler; from sklearn.metrics import balanced_accuracy_score as ba, roc_auc_score
P='data/multibench/'
def feats(xs):
    return np.stack([np.concatenate([x.mean(0),x.std(0),x[-1]]) for x in xs])
for ds in ('humor','mosei_multitask'):
    F={}
    for sp in ('train','valid','test'):
        d=AffectDataset(P+'humor/humor.pkl','humor',sp) if ds=='humor' else MoseiMultitask(P+'mosei_multitask/mosei_multitask_data.pkl',sp)
        X=[d[i] for i in range(len(d))]; V=[x[0][0] for x in X]; T=[x[0][1] for x in X]; Y=np.array([np.ravel(x[1]) for x in X],dtype=float)
        L=np.array([len(v) for v in V]); vz=np.array([(np.abs(v).sum()==0) for v in V]); fz=np.array([(np.abs(v).sum(1)==0).mean() for v in V]); keys=[v.tobytes() for v in V]; dup=len(keys)-len(set(keys)); 
        print(ds,sp,'n',len(L),'len q',np.percentile(L,[5,25,50,75,95]),'len=max',(L==L.max()).mean().round(3),'vision all-zero',vz.mean().round(4),'zero frames',fz.mean().round(3),'dup vision',dup,'dup text',len(T)-len(set(t.tobytes() for t in T)),'vis absmax',max(np.abs(v).max() for v in V))
        c=collections.Counter(L); p=np.array(list(c.values()))/len(L); print('   length entropy nats',-(p*np.log(p)).sum().round(2),'match by length only: loss ln128-H approx',round(np.log(128)-(-(p*np.log(p)).sum()),2))
        F[sp]=(np.nan_to_num(feats(V)),np.nan_to_num(feats(T)),L[:,None].astype(float),Y)
    tasks=['-'] if ds=='humor' else ['sentiment','happy','sad','anger','surprise','disgust','fear']
    for j,t in enumerate(tasks):
        y={s:(F[s][3][:,j]>0).astype(int) for s in F}; out=[]
        if y['train'].mean() in (0,1): continue
        for nm,ix in (('V',[0]),('T',[1]),('VT',[0,1]),('len',[2])):
            A={s:np.hstack([F[s][i] for i in ix]) for s in F}; sc=StandardScaler().fit(A['train']); A={s:np.clip(sc.transform(A[s]),-10,10) for s in A}
            best=max(((roc_auc_score(y['valid'],(m:=LogisticRegression(C=C,class_weight='balanced',max_iter=300).fit(A['train'],y['train'])).decision_function(A['valid'])),C,m) for C in (1e-4,1e-3,1e-2)),key=lambda z:z[0]); m=best[2]
            ml=MLPClassifier((128,),alpha=1.0,early_stopping=True,random_state=0,max_iter=60).fit(A['train'],y['train']); p=ml.predict_proba(A['test'])[:,1]; thr=np.median(ml.predict_proba(A['train'])[:,1]) if False else y['train'].mean()
            out.append(f"{nm} bacc {100*ba(y['test'],m.predict(A['test'])):.1f}/{100*ba(y['test'],p>thr):.1f} auc {roc_auc_score(y['test'],m.decision_function(A['test'])):.3f}/{roc_auc_score(y['test'],p):.3f}")
        print(ds,t,'pos',y['train'].mean().round(2),y['test'].mean().round(2),' | '.join(out),flush=True)
