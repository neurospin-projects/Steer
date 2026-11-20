# Appendix ablation — what the mechanism ablation does and does not prove

Local note, not pushed. Source data: `pareto_ssl/results_ablation_mech` (5 arms x
5 seeds) and `reprobe_20261028_crosslambda` (3 arms x 5 seeds).

---

## TL;DR of the TL;DR

Your sentence has two clauses. The ablation **proves the first outright** and
**supports the second in a narrower form than you may be assuming.**

| clause | status |
|---|---|
| "changing the loss weights alone can still lead to a common compromise across preferences" | **PROVEN** — analytically and empirically, paired per seed |
| "we therefore inject lambda directly in the encoder using low-rank adaptations" | **PROVEN that it makes the representation preference-dependent** (which loss weighting provably cannot). **NOT proven that this improves per-task accuracy or widens the front on Trifeature.** |

Write the appendix to the first framing and the sentence stands. Claim a Pareto
gain from the encoder injection on Trifeature and a reviewer with this table can
refute you.

---

## The table

Trifeature (`tri15_corr00`, 15-shape R, M1/M2), `simclr_simplex_enc_decomp_R`,
M = 5 preferences per step, `lam_club` 0.5, `dim` read-out, 100 epochs, 5 seeds
(42-46). Only the lambda mechanism varies; data, optimiser, schedule, dims,
seeds, grid and probe protocol are identical across arms.

| arm | (A) encoder W(lambda) | (B) loss weights | front diameter | PCG | paired dFD vs *neither* |
|---|---|---|---|---|---|
| *neither* | off | uniform | 0.616 +- 0.060 | 0.226 +- 0.009 | — (reference) |
| *loss only* | off | lambda-weighted | 0.637 +- 0.051 | 0.219 +- 0.025 | +0.020 +- 0.058  (2/5 seeds > 0) |
| *lora only* | on | uniform | 0.649 +- 0.078 | 0.231 +- 0.019 | +0.033 +- 0.113  (3/5) |
| *full* (STEER) | on | lambda-weighted | 0.657 +- 0.068 | 0.233 +- 0.012 | +0.040 +- 0.044  (4/5) |
| *uncond. LoRA* | frozen at centroid | uniform | 0.712 +- 0.042 | 0.238 +- 0.012 | +0.096 +- 0.099  (4/5) |

Paired differences use the same seed in both arms, which is the correct and more
powerful comparison here.

**Cross-lambda control** (pin the encoder's lambda, keep sweeping the read-out's;
measures whether the *representation* is preference-dependent at fixed probe
input dimensionality):

| arm | accuracy range across encoder lambda |
|---|---|
| *neither*, *loss only* | **0.000000** (all 5 seeds, exactly) |
| *lora only* | 0.066 – 0.099 |
| *full* | 0.078 – 0.220 |

---

## LaTeX, ready to paste

```latex
\begin{table}[t]
\centering
\small
\caption{Mechanism ablation on Trifeature. $\lambda$ enters our model at two
sites: the encoder weights $W(\lambda)$ and the loss weighting. We vary them
independently; everything else is held fixed. Mean $\pm$ s.d.\ over 5 seeds.
$\Delta_{\text{FD}}$ is the per-seed paired difference in front diameter against
the $\lambda$-blind reference.}
\label{tab:mech-ablation}
\begin{tabular}{llcccc}
\toprule
arm & $W(\lambda)$ & loss & front diam. & PCG & $\Delta_{\text{FD}}$ \\
\midrule
neither            & off      & uniform  & $0.616 \pm 0.060$ & $0.226 \pm 0.009$ & --- \\
loss only          & off      & $\lambda$-wtd & $0.637 \pm 0.051$ & $0.219 \pm 0.025$ & $+0.020 \pm 0.058$ \\
LoRA only          & on       & uniform  & $0.649 \pm 0.078$ & $0.231 \pm 0.019$ & $+0.033 \pm 0.113$ \\
\textbf{full (ours)} & on     & $\lambda$-wtd & $0.657 \pm 0.068$ & $0.233 \pm 0.012$ & $+0.040 \pm 0.044$ \\
uncond.\ LoRA      & centroid & uniform  & $0.712 \pm 0.042$ & $0.238 \pm 0.012$ & $+0.096 \pm 0.099$ \\
\bottomrule
\end{tabular}
\end{table}
```

---

## The appendix paragraph (this is the one that proves your sentence)

> **Loss weighting alone cannot separate preferences.** With a $\lambda$-blind
> encoder and plain projection heads, the three objectives $L_R$, $L_{U_1}$,
> $L_{U_2}$ do not depend on $\lambda$, so the per-step sum
> $\sum_{\lambda \in G} \big(\lambda_R L_R + \lambda_{U_1} L_{U_1} +
> \lambda_{U_2} L_{U_2}\big)$ collapses to $|G| \cdot L(\bar{\lambda})$ at the
> grid centroid $\bar{\lambda}$: every preference descends an identical gradient
> and the model converges to one common compromise. Table~\ref{tab:mech-ablation}
> confirms this empirically. Re-weighting the losses while leaving the encoder
> $\lambda$-blind (\emph{loss only}) is statistically indistinguishable from
> never using $\lambda$ at all (\emph{neither}): the paired per-seed difference in
> front diameter is $+0.020 \pm 0.058$, positive in only 2 of 5 seeds. The
> cross-$\lambda$ control makes the collapse exact rather than merely small ---
> pinning the encoder's preference while sweeping the read-out's changes accuracy
> by $0.000000$ in all five seeds, because in these arms the representation
> carries no preference information whatsoever. Injecting $\lambda$ into the
> encoder through low-rank adaptations removes this degeneracy by construction:
> the same control then moves accuracy by $0.066$--$0.099$ (\emph{LoRA only}) and
> $0.078$--$0.220$ (\emph{full}), i.e.\ $W(\lambda)$ yields a genuinely
> preference-dependent representation, which no choice of loss weights can
> produce on its own.

**Why this version is safe.** Every number in it is a measurement, and the claim
it makes is exactly the claim your sentence makes: loss weights alone collapse;
encoder injection removes the collapse. It does not assert that encoder injection
improves accuracy, so the weak front-diameter contrasts cannot be used against it.

---

## What you must NOT write, and why

Do not claim the encoder injection buys a better front on Trifeature. Three
findings in this data contradict it:

1. **No arm separates from the $\lambda$-blind reference.** Every paired
   difference is smaller than its own standard deviation. *lora only* is
   $+0.033 \pm 0.113$, positive in 3 of 5 seeds.
2. **The frozen-mix control scores highest.** *uncond. LoRA*, where the mix is
   pinned at the centroid and $\lambda$ is ignored, gives the largest front
   diameter (0.712) and the best PCG (0.238) of all five arms. A control that
   beats the method is a noise signature.
3. **Preference-specific gains do not materialise.** Across both conditioned arms
   and all three tasks, 0 of 6 cells show reliable diagonal dominance (the matched
   encoder $\lambda$ beating mismatched ones at that task's own vertex); *full* on
   $U_1$ is reliably **negative**, $-0.033 \pm 0.011$, backwards in 5 of 5 seeds.

Context that limits how far this generalises: Trifeature's shared task saturates
at $1.0000$ at every preference in every arm, including $\lambda$-blind. A task at
ceiling has no headroom in which steering could show up, so this is plausibly a
degenerate benchmark rather than an absent mechanism.

---

## Two experiments that would let you say more

1. **The same five arms on MOSEI.** If the $\lambda$-blind arm does *not*
   reproduce MOSEI, the mechanism is sound and Trifeature was simply the wrong
   testbed — and you could then claim the accuracy benefit there instead of here.
   This is the one that decides whether a claim or the framing has to change.
2. **`full` at `lam_club 0`.** $L_{U_1} = \text{nt\_xent} + \lambda_{\text{club}}
   \cdot \text{clamp(CLUB)}$, so weighting by $w_{u_1}$ also weights the
   decorrelation penalty: "focus on $U_1$" may mean "decorrelate $U_1$ from $R$ as
   hard as possible", destroying $U_1$ information. That would explain the one
   reliably backwards number in the whole study, and it is a fixable design bug
   rather than a dead idea.
