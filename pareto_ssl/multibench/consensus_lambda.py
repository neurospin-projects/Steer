#!/usr/bin/env python3
"""Select ONE operating point from a set of per-seed validation curves.

WHY NOT THE ARGMAX: the top of a preference curve is typically a plateau, and the
validation split is small (MOSEI: 373 samples, so one sample = 0.27 points). Picking
each seed's argmax therefore reports disagreement that is really a tie -- on MOSEI
one seed preferred a different preference by 0.27 points, i.e. a single validation
example, while that same preference ranked 14th of 15 in another seed. Counting
argmaxes gave 2/5 "agreement" on data where a single preference ranks 1st or 2nd in
all five seeds.

THE RULE (validation only -- test is never consulted):
    1. eps = mean over preferences of the seed-to-seed sd  (the measurement noise)
    2. a seed ACCEPTS a preference if  best_of_that_seed - score <= eps
    3. consensus = the preference accepted by the MOST seeds
    4. ties broken on WORST rank, then MEAN rank
Acceptance is primary because it is the operational question -- would every seed be
content with this preference -- whereas mean rank is only a proxy for it. It also
degrades legibly: if no preference is accepted by all seeds the maximum count drops
and that is visible, whereas mean rank always returns something that looks equally
confident. Rank is used for the tie-break rather than raw score because seeds differ
in overall level; ranking within a seed removes that offset. Worst rank precedes mean
rank so a preference that never falls far is preferred to one that is merely good on
average.

A scalar eps is used rather than a per-seed one: with per-seed tolerances a noisy
seed accepts almost anything, which weakens the criterion exactly where it should be
strict.

REPORTED ALONGSIDE, so the choice can be judged rather than trusted:
    worst rank     how far the consensus ever falls in any single seed
    eps            mean seed-to-seed sd across preferences = the noise floor
    regret         what each seed gives up by using the consensus instead of its
                   own argmax; a seed "accepts" if regret <= eps
    seed-pair rho  Spearman between seeds over the full curve: do seeds agree on
                   the SHAPE, not just the peak?
    leave-one-out  is the same consensus chosen from every subset of n-1 seeds?
                   If not, the choice is driven by one seed and should not be used.

Usage:
    python consensus_lambda.py "logs/dimro_enc_s*.out"
    python consensus_lambda.py "results_corr_sweep/_parts/*/results_readout_dim.json" --task share
"""
import argparse, glob, itertools, json, os, re, statistics as st
from scipy import stats as S

_SWEEP = re.compile(r'\((\d\.\d\d),(\d\.\d\d),(\d\.\d\d)\)\s+([\d.]+)')


def load(pattern, task):
    """Return {seed: {lam_tuple: score}} from probe logs or results json."""
    out = {}
    for f in sorted(glob.glob(pattern)):
        sd = re.search(r'[_s](\d{2})(?:[._]|$)', os.path.basename(f))
        seed = int(sd.group(1)) if sd else len(out)
        if f.endswith('.json'):
            r = json.load(open(f))
            k = next((x for x in r if isinstance(r[x], dict) and 'curve' in r[x]), None)
            if not k:
                continue
            c = r[k]['curve']
            key = {'share': 'share', 'u1': 'unique1', 'u2': 'unique2'}.get(task, task)
            if key not in c:
                continue
            out[seed] = {tuple(p): v for p, v in zip([tuple(x) for x in c['preferences']], c[key])}
        else:
            t = open(f, errors='ignore').read()
            blk = re.split(r'λ sweep on valid', t)
            if len(blk) < 2:
                continue
            pts = _SWEEP.findall(blk[1])[:15]
            if len(pts) == 15:
                out[seed] = {tuple(map(float, p[:3])): float(p[3]) for p in pts}
    return out


def consensus(cur):
    seeds = sorted(cur)
    lams = list(cur[seeds[0]])
    rk = {s: {l: i + 1 for i, l in enumerate(sorted(cur[s], key=lambda l: -cur[s][l]))}
          for s in seeds}
    mean_rank = {l: st.mean(rk[s][l] for s in seeds) for l in lams}
    worst_rk = {l: max(rk[s][l] for s in seeds) for l in lams}
    eps = (st.mean(st.stdev([cur[s][l] for s in seeds]) for l in lams)
           if len(seeds) > 1 else 0.0)
    # acceptance first, then worst rank, then mean rank
    accept_n = {l: sum(max(cur[s].values()) - cur[s][l] <= eps for s in seeds) for l in lams}
    top = max(accept_n.values())
    tied = [l for l in lams if accept_n[l] == top]
    best = min(tied, key=lambda l: (worst_rk[l], mean_rank[l]))
    regret = [max(cur[s].values()) - cur[s][best] for s in seeds]
    rhos = [S.spearmanr([cur[a][l] for l in lams], [cur[b][l] for l in lams])[0]
            for a, b in itertools.combinations(seeds, 2)]
    loo = {}
    for s in seeds:
        sub = [x for x in seeds if x != s]
        e2 = (st.mean(st.stdev([cur[t][l] for t in sub]) for l in lams) if len(sub) > 1 else 0.0)
        an = {l: sum(max(cur[t].values()) - cur[t][l] <= e2 for t in sub) for l in lams}
        tp = max(an.values()); td = [l for l in lams if an[l] == tp]
        mr = {l: st.mean(rk[t][l] for t in sub) for l in lams}
        wr = {l: max(rk[t][l] for t in sub) for l in lams}
        loo[s] = min(td, key=lambda l: (wr[l], mr[l]))
    return dict(best=best, seeds=seeds, mean_rank=mean_rank[best],
                accept_n=accept_n, n_tied=len(tied), top_accept=top,
                worst_rank=max(rk[s][best] for s in seeds),
                ranks=[rk[s][best] for s in seeds], eps=eps, regret=regret,
                accept=sum(r <= eps for r in regret), rho=(st.mean(rhos) if rhos else float('nan')),
                rhos=rhos, loo=loo, n_lam=len(lams))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", help="glob of probe logs (*.out) or results json")
    ap.add_argument("--task", default="share",
                    help="for json input: share | u1 | u2 (logs always use the sweep block)")
    a = ap.parse_args()
    cur = load(a.pattern, a.task)
    if len(cur) < 2:
        raise SystemExit(f"need >=2 seeds, found {len(cur)} for {a.pattern!r}")
    r = consensus(cur)
    b = r['best']
    print(f"\n  seeds: {r['seeds']}   preferences: {r['n_lam']}")
    print(f"\n  CONSENSUS  λ = ({b[0]:.2f}, {b[1]:.2f}, {b[2]:.2f})")
    print(f"    mean rank      {r['mean_rank']:.2f}   per-seed ranks {r['ranks']}")
    print(f"    worst rank     {r['worst_rank']} of {r['n_lam']}")
    print(f"    eps (noise)    {r['eps']:.2f}")
    print(f"    regret         mean {st.mean(r['regret']):.2f}   max {max(r['regret']):.2f}")
    print(f"    accepted by    {r['accept']}/{len(r['seeds'])} seeds (regret <= eps)"
          f"   [selection: max acceptance = {r['top_accept']}/{len(r['seeds'])}, "
          f"{r['n_tied']} preference(s) tied]")
    print(f"    seed-pair rho  {r['rho']:+.3f}   ({len(r['rhos'])} pairs, "
          f"{sum(x > 0 for x in r['rhos'])} positive)")
    stable = all(v == b for v in r['loo'].values())
    print(f"    leave-one-out  {'STABLE - same lambda from every n-1 subset' if stable else 'UNSTABLE:'}")
    if not stable:
        for s, v in r['loo'].items():
            if v != b:
                print(f"                   without seed {s} -> ({v[0]:.2f},{v[1]:.2f},{v[2]:.2f})")
    verdict = ("USABLE" if stable and r['accept'] == len(r['seeds'])
               else "WEAK - report with caveats")
    print(f"\n    verdict: {verdict}")
    print(f'\n    evaluate test at it with:  --fixed_lam "{b[0]},{b[1]},{b[2]}"\n')


if __name__ == "__main__":
    main()
