import sys; src=open(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/model.py').read().split("res={}\n")[0]; exec(src)
# scale-free: AUC-like retrieval = P(true partner more similar than a random negative), chance .5; and top-1 of 32
@torch.no_grad()
def go(d,plain,p):
    ev,et,H,_,_=TR.build(ds,dev,plain=plain)
    for m,f in ((ev,'enc_v'),(et,'enc_t')): m.load_state_dict(torch.load(f'{d}/{f}.pth',map_location=dev,weights_only=True)); m.eval()
    for k,h in H.items(): h.load_state_dict(torch.load(f'{d}/proj_{k}.pth',map_location=dev,weights_only=True)); h.eval()
    s=S[SP]; rng=np.random.default_rng(1); n=len(s['L']); wr,w1,w2=P[p]; N=lambda x:F.normalize(x,dim=-1)
    z={(m,v):H[m+'_r'](N(run(e,s[v][i],wr,w))) for i,(m,e,w) in enumerate((('v',ev,w1),('t',et,w2))) for v in 'abc'}
    def rk(x,y,bb):
        a=[];t=[]
        for i in bb:
            q=x[i]@y[i].T; dg=q.diag()[:,None]; off=~torch.eye(len(i),dtype=bool,device=dev); w=((q<dg)&off).float()+.5*((q==dg)&off).float(); a.append(float(w.sum()/off.sum())); t.append(float((q.argmax(1)==torch.arange(len(i),device=dev)).float().mean()))
        return np.mean(a),np.mean(t)
    rb=batches(np.arange(n),32,rng); sl=samelen(s['L'],32,rng)
    return dict(shared_aug=rk(z['v','a'],z['t','a'],rb),indep_aug=rk(z['v','a'],z['t','b'],rb),clean=rk(z['v','c'],z['t','c'],rb),clean_samelen=rk(z['v','c'],z['t','c'],sl))
for SP,arm in [(q,w) for q in ('test','train') for w in ('V1x10','E31plain','E34R','E39B','E31excl')]:
    r=[go(*M[f'{arm}|{s}'],'C' if arm=='E31plain' else 'R') for s in (42,43,44)]
    print(ds,SP,arm,'@R' if arm!='E31plain' else '',{k:'auc %.3f top1/32 %.3f'%tuple(np.mean([x[k] for x in r],0)) for k in r[0]},flush=True)
