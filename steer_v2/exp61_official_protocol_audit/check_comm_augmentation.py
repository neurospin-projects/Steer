"""Runs the released CoMM augmentation and compares the frames dropped in the two modalities.   python3 check_comm_augmentation.py <CoMM>/dataset/multibench.py"""
import sys, re, numpy as np, torch
from typing import *
from collections.abc import Iterable
src=open(sys.argv[1]).read(); src=src[src.index('class AugMapper'):]
ns=dict(np=np,torch=torch); exec("from typing import *\nfrom collections.abc import Iterable\nfrom torchvision.transforms import *\nclass GaussianBlur: pass\n",ns); exec(src,ns)
A=ns['MultiBenchAugmentations']
for spec in ("drop+noise","drop","multi_drop+noise","noise+drop"):
    a=A(augmentations=spec); same=diff=0; none=0
    for t in range(600):
        np.random.seed(t); torch.manual_seed(t); X=[np.ones((20,3),np.float32),np.ones((20,4),np.float32)]
        Y=a(X); m=[np.abs(y-np.round(y.mean())).sum()*0+ (np.abs(y).max(1)<0.6) for y in Y]
        if not (m[0].any() or m[1].any()): none+=1
        elif (m[0]==m[1]).all(): same+=1
        else: diff+=1
    print(spec,'| drops nothing',none,'same mask in both modalities',same,'different masks',diff)
