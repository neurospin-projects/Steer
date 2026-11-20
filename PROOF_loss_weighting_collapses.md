# Why loss weighting alone yields a common compromise

Reviewer question: justify "Changing the loss weights alone can still lead to a
common compromise across preferences."

It is provable for our setting, not merely observed.

## Setting

Representation z = g(f_theta(x)). The three objectives L_R, L_U1, L_U2 are
functions of z alone. For a preference lambda = (l_R, l_U1, l_U2) in the
2-simplex,

    L(lambda; theta) = l_R * L_R(theta) + l_U1 * L_U1(theta) + l_U2 * L_U2(theta)

"Loss weights alone" means the network is lambda-blind: z does not depend on
lambda, hence neither do L_R, L_U1, L_U2.

## Proposition

Let G be the preference grid and lambda_bar its mean. Over one complete cycle
of the sampler,

    sum_{lambda in G} L(lambda; theta) = |G| * L(lambda_bar; theta)

## Proof

L_R, L_U1 and L_U2 do not depend on lambda, so the sum factorises:

    sum_lambda L(lambda; theta)
      = (sum_lambda l_R) L_R + (sum_lambda l_U1) L_U1 + (sum_lambda l_U2) L_U2
      = |G| [ lbar_R L_R + lbar_U1 L_U1 + lbar_U2 L_U2 ]
      = |G| L(lambda_bar; theta).                                            []

The gradient factorises the same way, so the optimisation trajectory is that of
the single fixed objective L(lambda_bar).

## The premises, verified in the implementation

| premise | check |
|---|---|
| lambda_bar is the centroid | `simplex_grid(5)` mean = (0.333333, 0.333333, 0.333333) |
| annealing preserves it | annealed mean = centroid at tau = 0, .25, .5, .75, 1 (the map is permutation-equivariant) |
| the cycle mean is exact, not stochastic | `PrefCycle` visits each of the 15 preferences exactly once per cycle; with M=5 the cycle is 3 steps |

Because the grid is symmetric, L(lambda_bar) = (L_R + L_U1 + L_U2)/3 -- the
uniform objective. Training therefore converges to ONE theta* and ONE
representation, shared by every preference: a single common compromise, with no
family of operating points.

## Two consequences

1. In that setting any measured spread across lambda cannot come from the
   representation. It can only come from the read-out, which allocates a
   different dimension subset per lambda -- selection over a fixed
   representation, not preference-conditioned learning.

2. Conditioning the weights breaks the degeneracy. With
   W(lambda) = W_0 + (alpha/r)(l_R A_R B_R + l_U A_U B_U), z depends on lambda,
   so L_R, L_U1, L_U2 do too, the sum no longer factorises, and
   sum_lambda L(lambda; theta) != |G| L(lambda_bar; theta) in general.

The codebase already states the first half of this at `benchmark.py:1220`: with a
lambda-blind encoder and plain heads, "every head output is identical at every
preference ... i.e. training at the MEAN preference".

## Empirical confirmation

The 2x2 ablation (`--ablation {neither, loss_only, lora_only, full}`) tests it:
`neither` and `loss_only` must coincide to within seed noise, while the
conditioned arms separate. See ABLATION_lambda_source.md once those runs land.
