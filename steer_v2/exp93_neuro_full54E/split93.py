import sys,json,csv,re,numpy as np; sys.path.insert(0,"steer_neuro"); from paired_dataset import paired_subjects
s=paired_subjects(); pool=s[:-16]; f='/neurospin/dico/data/deep_folding/current/datasets/UkBioBank/participants_sex_age_site_502356-subjects.csv'; L={}
for r in csv.DictReader(open(f)): L[re.sub(r"^sub-","",r['participant_id'])]=(r['Sex'],r['Ageattendedimaging'],r['ImagingName'])
k=lambda q: re.sub(r"^sub-","",str(q)); ok=[q for q in pool if k(q) in L and L[k(q)][0] in("0","1","0.0","1.0") and L[k(q)][1] not in("","nan")]; print(len(s),len(pool),"with sex and age",len(ok),"sites",len({L[k(q)][2] for q in ok}))
p=np.random.default_rng(930).permutation(len(ok)); te=sorted(ok[i] for i in p[:7000]); va=[ok[i] for i in p[7000:12000]]
json.dump(dict(rule="subjects with sex and age, default_rng(930), first 7000 test, next 5000 validation, the first 2000 of these also monitor the self-supervised losses",test=te,val=va),open("icml_outputs/exp93/split_ukb.json","w"))
for n,q in (("test",te),("val",va)): a=np.array([float(L[k(i)][1]) for i in q]); x=np.array([float(L[k(i)][0]) for i in q]); print(n,len(q),"age",a.mean().round(1),a.std().round(1),"sex code 1",x.mean().round(3))
