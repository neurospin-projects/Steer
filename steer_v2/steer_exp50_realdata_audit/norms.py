import torch,glob,os,json,re,collections,sys
B='icml_outputs/jeanzay_backup/icml_v2'
def norms(p):
    sd=torch.load(p,map_location='cpu',weights_only=True); o={}
    ls=[k[:-4] for k in sd if k.endswith('.A_r')]
    for l in ls:
        w=sd[l+'.linear.weight'].norm(); o[l]=tuple(float((sd[f'{l}.A_{b}']@sd[f'{l}.B_{b}']).norm()/w) for b in 'ru')
    return o
out={}
def add(tag,d):
    r={}
    for m in ('v','t'):
        p=f'{d}/enc_{m}.pth'
        if not os.path.exists(p): return
        n=norms(p)
        if not n: return
        for j,b in enumerate('RU'):
            x=[v[j] for v in n.values()]; r[m+b]=sum(x)/len(x); r[m+b+'max']=max(x)
    out.setdefault(tag,[]).append(r)
for ds in ('humor','mosei_multitask'):
    for d in glob.glob(f'{B}/v1_ckpts/multibench/{ds}/approach5/*seed4?'): add((ds,'V1 x10 no routing'),d)
    for d in glob.glob(f'{B}/v1_ckpts/multibench/{ds}/approach5/ablation/*ablfull*seed4?'): add((ds,'V1 x10 no routing'),d)
    for a in ('steerv2_exclusive_pref_lc0.25','steerv2_none_pref_lc0.25','steerv2_fixedC_lc0.25'):
        for s in (42,43,44): add((ds,'E31 '+a[8:]),f'{B}/icml_outputs/exp31_real_world/checkpoints/{ds}/{a}_seed{s}')
    for fl in ('1-0-0','0-1-0','0-0-1'):
        for s in (42,43,44): add((ds,'E34 fixed '+fl),f'{B}/icml_outputs/exp34_specialists/checkpoints/{ds}/steerv2_fixedC_fl{fl}_lc0.25_seed{s}')
    for a in ('0_e39B','0.25_e39A','0.25_e39F05'):
        for s in (42,43,44):
            b=f'{B}/icml_outputs/exp39_club_steering/checkpoints/{ds}/steerv2_exclusive_pref_lc{a}_seed{s}'
            for sn in ('snap_e010','snap_e020','snap_e030','snap_e040','snap_e050','snap_e060','snap_e100',''): add((ds,'E39'+a.split('39')[1]+' '+(sn[-4:] or 'final')),f'{b}/{sn}')
for k,v in out.items():
    print(k[0][:5],f'{k[1]:26s}n={len(v)}',' '.join(f"{q}={sum(x[q] for x in v)/len(v):.3f}(max {max(x[q+'max'] for x in v):.2f})" for q in ('vR','vU','tR','tU')))
