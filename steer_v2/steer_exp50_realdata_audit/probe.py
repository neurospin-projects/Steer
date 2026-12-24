import sys; MP=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/model.py'; s_=open(MP).read(); exec(s_.split("S={}\n")[0]); exec("def run"+s_.split("def run")[1].split("def cka")[0]); exec("V=B+"+s_.split("\nV=B+")[1].split("res={}\n")[0]) if False else None
from sklearn.linear_model import LogisticRegression; from sklearn.neural_network import MLPClassifier; from sklearn.preprocessing import StandardScaler; from sklearn.metrics import balanced_accuracy_score as ba, roc_auc_score as au
X={};Y={};LN={}
for sp in ('train','valid','test'):
    d=AffectDataset('data/multibench/humor/humor.pkl','humor',sp) if ds=='humor' else MoseiMultitask('data/multibench/mosei_multitask/mosei_multitask_data.pkl',sp)
    z=[d[i] for i in range(len(d))]; X[sp]=[pad([x[0][k] for x in z]) for k in (0,1)]; Y[sp]=np.array([np.ravel(x[1]) for x in z],float); LN[sp]=np.array([len(x[0][0]) for x in z])
p=np.unique(LN['test'],return_counts=True)[1]/len(LN['test']); print(ds,'length-only expected top1/32 %.3f'%(np.sum(1-(1-p)**32)/32))
T={'-':0} if ds=='humor' else dict(sentiment=0,happy=1,sad=2,anger=3,disgust=5)
@torch.no_grad()
def feat(d_,plain):
    ev,et,_,_,_=TR.build(ds,dev,plain=plain)
    if d_:
        for m,f in ((ev,'enc_v'),(et,'enc_t')): m.load_state_dict(torch.load(f'{d_}/{f}.pth',map_location=dev,weights_only=True))
    ev.eval();et.eval(); return {s:torch.cat([F.normalize(run(e,X[s][k],1/3,1/3),dim=-1) for k,e in enumerate((ev,et))],1).cpu().numpy() for s in X}
def pr(A,mlp):
    sc=StandardScaler().fit(A['train']); A={s:np.clip(sc.transform(A[s]),-10,10) for s in A}; o=[]
    for j in T.values():
        y={s:(Y[s][:,j]>0).astype(int) for s in A}
        m=max(((au(y['valid'],(q:=LogisticRegression(C=C,class_weight='balanced',max_iter=300).fit(A['train'],y['train'])).decision_function(A['valid'])),C,q) for C in (1e-3,1e-2,1)),key=lambda z:z[0])[2]
        r=[100*ba(y['test'],m.predict(A['test'])),au(y['test'],m.decision_function(A['test']))]
        if mlp:
            q=MLPClassifier((128,),alpha=1.,early_stopping=True,random_state=0,max_iter=60).fit(A['train'],y['train']); pp=q.predict_proba(A['test'])[:,1]; r+=[100*ba(y['test'],pp>y['train'].mean()),au(y['test'],pp)]
        o.append(r)
    return np.array(o)
for a,pth,pl in (('random init',None,0),('E31plain','exp31_real_world/checkpoints/{}/steerv2_plain_lc0.25_seed{}',1),('E39B','exp39_club_steering/checkpoints/{}/steerv2_exclusive_pref_lc0_e39B_seed{}',0)):
    r=[]
    for s in (42,43,44): torch.manual_seed(s); r.append(pr(feat(pth and E3+pth.format(ds,s),pl),True))
    m=np.mean(r,0); print(ds,a,'h1+h2 @C lin bacc/auc | MLP bacc/auc',{t:'%.1f/%.3f | %.1f/%.3f'%tuple(m[i]) for i,t in enumerate(T)},flush=True)
