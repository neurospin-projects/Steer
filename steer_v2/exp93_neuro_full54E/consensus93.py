import numpy as np,sys; sys.path.insert(0,"."); import eval93 as E, torch
R=sys.argv[1]; runs=sys.argv[2:]
for t in ("cognition","isomap","prematurity"):
    for rep in ("heads4","h12","h1","h2"):
        Z=[np.load(f"{R}/eval/{r}__{t}__{rep}.npz") for r in runs]; lam=Z[0]["lam"]; fo=Z[0]["folds"]; I=np.stack([z["inner"] for z in Z]); b=I.mean(0).argmax(-1); s=[]
        for z in Z:
            o=np.zeros_like(z["pred"][:,0])
            for r in range(len(fo)):
                for k in range(b.shape[1]): q=fo[r]==k; o[r][:,q]=z["pred"][r,b[r,k]][:,q]
            s.append(E.score(t,o,z["y"],fo))
        u,c=np.unique(lam[b],return_counts=True); p0=float(np.load(f"{R}/eval/pretrained__{t}__{rep}.npz")["scores"][0]) if rep!="heads4" else np.nan; i=c.argsort()[::-1][:3]
        print("CONS",t,rep,"one preference for all seeds",round(np.mean(s),3),"+-",round(np.std(s,ddof=1),3),"| chosen in outer folds",[(str(u[j]),int(c[j])) for j in i],"| centroid",round(np.mean([z["scores"][15] for z in Z]),3),"| best mean on scored subjects (biased)",round(np.stack([z["scores"] for z in Z]).mean(0).max(),3),"| pretrained",round(p0,3))
