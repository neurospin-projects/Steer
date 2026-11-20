# λ-Conditioned Multimodal SSL
## Three weeks: from a negative result to a mechanism

*Slide-by-slide content. 16 slides + 4 backup. Every number traceable to a file on disk.*

---

# SLIDE 1 — Title / the arc

**We had a negative result. We now have an explanation for it, with a controlled experiment behind it.**

Three weeks ago: *λ-conditioning doesn't give selectable representations on real data.* True, but unexplained.

Today: *λ only works along axes where genuinely unique information exists — and we can switch that on and off on demand.*

Say this out loud on slide 1. It's the difference between "our method didn't work" and "we found the condition under which it works."

---

# SLIDE 2 — Where we started

| | |
|---|---|
| **Method** | one model emits a family `z(λ)` over the redundancy↔uniqueness trade-off |
| **Promise** | pick the operating point at inference, per task |
| **Status 3 weeks ago** | λ* at chance on all real data; a fixed λ beats per-run selection |

**The question that drove everything since:** *why does this work on synthetic data and fail on real data?*

---

# SLIDE 3 — Method: what λ actually controls

```
preference p = (λ_R, λ_U_vision, λ_U_text),  Σ = 1
vision head sees (λ_R, λ_U_vis)     text head sees (λ_R, λ_U_txt)
loss = λ_R·L_R + λ_U_vis·L_U_vis + λ_U_txt·L_U_txt
```

15 preferences on a triangular grid. Seven architectures built: weight-space
interpolation (`simplex`), output mixing (`simplex4h`, `_norm`), a true 3-way
blend (`simplex6h`), encoder conditioning (`palora_enc`), and a 1-D controller
(`duo_txt`).

---

# SLIDE 4 — Result that survives everything: the architecture wins

MOSEI, Acc2 zero-included, matched protocol.

| method | n | Acc2 |
|---|---|---|
| **simplex6h** | 3 | **68.18 ± 0.84** |
| simplex4h_norm | 3 | 67.73 ± 0.61 |
| palora_enc | 5 | 67.44 ± 0.89 |
| **duo_txt** | **12** | **67.42 ± 0.78** |
| simplex4h | 3 | 67.32 ± 0.37 |
| simplex ap4 | 5 | 66.53 ± 0.41 |
| CoMM | 5 | 64.51 ± 1.06 |
| FactorCL | 5 | 63.37 ± 0.65 |

**+3 to +7 over both baselines, t = 4–12.**

Claim it as *the family beats the baselines* — never as a single best arm, and
never as "λ-conditioning gives +4" (Slide 14 explains why).

---

# SLIDE 5 — But not universal: MOSI and HUMOR

Balanced accuracy, 5 seeds, `factorcl_based` backbone throughout.

| MOSI | mean | | HUMOR | mean |
|---|---|---|---|---|
| GMC | **59.60** | | **Ours** | **59.57** |
| CoMM | 58.92 | | FactorCL | 59.33 |
| Ours | 58.24 | | CoMM | 58.86 |
| FactorCL | 55.98 | | GMC | 58.77 |

- MOSI: beats FactorCL **+2.26, 5/5 seeds, t = +4.09**; loses to CoMM and GMC.
- HUMOR: total spread across four methods is **0.79 pts** — nothing separates.

**Why MOSEI is different — training rows:** MOSEI 16,265 · HUMOR 8,074 · MOSI 1,284.
On MOSI every method sits at ~+8 over chance and plain accuracy is *below* the
majority baseline. Floor effect, not a method failure.

---

# SLIDE 6 — The hypotheses (this is the spine of the talk)

Nine falsifiable hypotheses for why real data fails. Status after three weeks:

| H | hypothesis | verdict |
|---|---|---|
| H1 | uniqueness must exist | supported, confounded |
| **H2** | **uniqueness must be separable from redundancy** | **SUPPORTED — controlled experiment** |
| H3 | the label must use both modalities | supported, confounded |
| H4 | targets must differ in modality basis | supported, confounded |
| **H5** | **controller dim must match live dim** | **NULL — tested, no effect** |
| **H6** | **gradient conflict drives it** | **REFUTED** |
| **H7** | **the probe/metric is blind to what λ changes** | **REFUTED** |
| H8 | trifeature's probes sit too close to its objective | open |
| H9 | label noise | open |

Three killed, one supported, one null. That's the work.

---

# SLIDE 7 — H6 refuted: gradient conflict is not the driver

Encoder-width sweep — the one place conflict was *manipulated*, not observed.

```
r(cos_head, endpoint CKA) = +0.824   within-arm +0.995 / +1.000   CAUSAL
r(cos_head, Acc2)         = -0.217                                NOTHING
adjacent-λ CKA   0.947 at max conflict vs 0.959 at default        UNMOVED
```

Conflict is **controllable** and predicts representational separation almost
perfectly. It predicts downstream accuracy at nothing, and does not touch the
local flatness that makes λ* arbitrary.

*(And it was never logged on trifeature — `grep -c "cos_sim" benchmark.py` → 0 —
so no claim linking conflict to the trifeature success is supportable.)*

---

# SLIDE 8 — H7 refuted: it is not the probe's fault

The leading explanation was: *linear CKA and a linear probe are blind to the same
thing, so λ's effect is invisible by construction.* We finally measured trifeature.

```
                              adj CKA   endpoint
TRIFEATURE  lora_simplex       0.9866    0.8127
TRIFEATURE  simplex6h          0.9781    0.7324
TRIFEATURE  simplex4h          0.9636    0.6178
TRIFEATURE  single_per_batch   0.9316    0.3669
------------------------------------------------
MOSEI band (same grid, same formula)  0.917 - 0.968
```

**Trifeature is inside — and at the top of — the MOSEI band.** And the arm with
λ* within-seed variance of **exactly 0.0000** (`lora_simplex`) has the *highest*
CKA of all five.

By the code's own threshold (`≥0.85` = "λ sweep will be cosmetic") every
trifeature arm is "cosmetic" — including the one where λ works perfectly.

**Consequence: drop the `_interpret_cka` verdicts from the paper.** The threshold
has no empirical support. Third independent CKA decoupling: CKA↔accuracy,
CKA↔λ-selectability, CKA↔frontier quality.

---

# SLIDE 9 — H5 null: matching the controller to the data changes nothing

MOSEI's own diagnostics say which coordinate is dead:

```
vision only 63.85 | text 74.57 | concat 74.56    -> vision adds nothing
vision ⊥ text 54.03 (chance)                     -> no vision-unique info
corr(λ-profile, λ_U_vision) = +0.118             dead
corr(λ-profile, λ_U_text)   = -0.794             live
```

So we built **`duo_txt`**: a 1-D controller over (redundancy, text-uniqueness),
vision-uniqueness axis deleted. Structurally identical to `simplex4h_norm` —
same heads, same mixing, same save/load — **only the preference set differs.**

| | Acc2 | Δ vs matched control | t |
|---|---|---|---|
| duo_txt (1-D) | 67.42 ± 0.78 (n=12) | −0.59 | −1.37 |

**No difference.** The dead coordinate was *inert*, not harmful. Supports H1 over
H5: MOSEI simply has nothing for the third axis to select.

---

# SLIDE 10 — λ* stability: a pre-registered negative

Pre-registered before the data existed: H0 = λ* uniform over 15 grid points;
statistic = largest cluster within 2 grid steps; n = 12 for 94 % power.

```
largest cluster : 7 of 12       expected under null : 6.17
p = 0.3433      VERDICT: NOT ESTABLISHED
```

**Even with the controller restricted to the one live axis, λ* is not
reproducible.** At 94 % power this is a real negative, not an underpowered null.

Worth showing the raw values — they are bimodal, not random:

```
% redundancy per seed:  0, 100, 14, 7, 14, 100, 7, 100, 0, 14, 79, 100
```

Eleven of twelve at one end or the other; the interior is never chosen. *(Post-hoc
— the interval was picked after seeing the data.)*

---

# SLIDE 11 — H2 SUPPORTED: the headline experiment

**The only experiment in the project that varies one condition.** Architecture,
tasks, probe, grid, epochs, seeds all fixed; only `corr(U2, R)` changes.

Built four synthetic datasets, |R| = 15, with a compensating draw that holds U2's
class marginal exactly uniform at every level — so class imbalance cannot
masquerade as the effect.

### First define **span** (do this slowly — it is the whole result)

For each of the 15 preferences we probe three accuracies. **Span = max − min
across preferences.** It is not how *good* the model is — it is how much λ can
*move* it. Span ≈ 0 means λ is a knob connected to nothing.

```
corr:          0.00      0.25      0.50
u2 span      0.2511 -> 0.1979 -> 0.1488    r = -0.723   t = -3.78   MONOTONE
u1 span      0.0499 -> 0.0622 -> 0.0913    r = +0.670   t = +3.26
share span   0.3183 -> 0.3119 -> 0.3061    flat
```

**Contaminate an axis and λ loses its grip on that axis — smoothly, in proportion
to the dose.**

---

# SLIDE 12 — Two checks that make Slide 11 believable

**It is not a label tautology.** If u2 collapsed merely because "U2 became R and
share is near-ceiling", the unique2 curve would start tracking the share curve:

```
r(share, unique2):   corr0 = 0.053   corr25 = 0.104   corr50 = -0.230
```
Goes the wrong way. `unique2` still measures something distinct.

**The frontier rotates rather than shrinks** — but only in one architecture:

```
u2/u1 span ratio     lora_simplex 6.11 -> 1.74 (t = -2.59, 10/10 seeds separate)
                     simplex6h    2.82 -> 2.18 (t = -1.62, not resolved)
```

`simplex6h` starts already balanced (2.82 vs 6.11) with double the u1 span, so it
has no slack to rotate into. **Report rotation as specific to `lora_simplex`.**
Its u2 decline is the same direction at d = −1.00, but n = 5 gives only 24 % power
— *unresolved*, not absent.

---

# SLIDE 13 — Connecting to MOSEI, honestly

MOSEI shows exactly the end state the sweep produces:

```
vision ⊥ text = 54.03 (chance)   ->  the corr→1 limit
λ_U_vision  +0.118  dead axis    ->  what the sweep produces at high corr
λ_U_text    -0.794  live axis
```

**State the limits of the analogy on the slide:**

- In trifeature we changed the *labels*; MOSEI's target (sentiment) is untouched.
- MOSEI has no ground-truth "vision-unique" label, so u2-span has no counterpart
  there. The two are measured with different instruments.
- `vision ⊥ text = 54.03` strictly means "no vision-unique info **about
  sentiment**".

So: a **demonstrated mechanism** plus a **symptom consistent with it**, not the
same quantity measured twice. Saying this yourself is stronger than being asked.

---

# SLIDE 14 — Where the +4 comes from (we don't fully know)

Every λ-variant lands in 66.5–68.2 **regardless of controller dimension, where λ
acts, or head count**. Baselines sit at 63.4–64.5. That is a family-vs-family gap,
not a λ gap.

Two candidate explanations we tested and eliminated:

| hypothesis | test | result |
|---|---|---|
| we get more probe features (128 vs 40) | FactorCL 40-d vs 80-d, same ckpts | **−0.05** |
| | ours 128-d vs 64-d, 13 runs | **−0.69** (smaller is *better*) |

Feature count is not it. **The λ-free SimCLR control was never run**, so we cannot
separate "our objective + head structure" from "λ". Say so.

**Also disclose:** evaluation-time head budgets differ — simplex6h 25,584 params,
FactorCL 13,120, CoMM 3,240. Parameter count does *not* order the results
(FactorCL has 4× CoMM's budget and scores a point below it), and a
capacity-matched CoMM (25,626 params) is now implemented to close the objection.

---

# SLIDE 15 — What we now believe

**Solid**
- MOSEI +3 to +7 over FactorCL and CoMM, 5 seeds, matched protocol
- λ-selection is negative on real data, with calibrated and pre-registered tests
- **Contaminating an axis destroys λ's control of it, monotonically (H2)**
- Gradient conflict (H6) and probe blindness (H7) are both **refuted**
- Controller dimension (H5) makes **no difference**

**Open**
- Why the +4 exists — the λ-free control was never run
- Whether the rotation generalises beyond `lora_simplex`
- H8 (evaluation/objective alignment), H9 (label noise)

**Dead**
- Per-run λ selection · argmax λ* · "different tasks pick different λ" · CKA as a
  predictor of anything downstream

---

# SLIDE 16 — The story, in one paragraph

> Preference-conditioned multimodal SSL produces a usable, selectable family only
> when each modality carries unique predictive information that is *separable*
> from what the modalities share. We demonstrate this causally: contaminating a
> synthetic uniqueness axis destroys λ's control over it, monotonically and in
> proportion to the contamination, while leaving the shared axis intact. Three
> real affect benchmarks sit at the degenerate end of that spectrum — MOSEI's
> vision stream carries nothing beyond text — and there λ* is at chance and a
> fixed operating point beats per-run selection. The architecture is still worth
> having: at a single fixed λ it beats FactorCL and CoMM by 3–7 points on MOSEI.
> λ-conditioning buys a better architecture, not run-time adaptivity.

---

# BACKUP B1 — Span, explained with real rows
Show the corr00 vs corr50 seed-44 tables side by side; point at the `unique2`
column sliding 0.4272→0.1644 in one and 0.4162→0.3068 in the other.

# BACKUP B2 — Pre-registration
The λ* test was registered in the script docstring before seeds 47–53 existed:
statistic, tolerance, n, and critical value all fixed in advance.

# BACKUP B3 — Things we got wrong and caught
CKA invariance (orthogonal + isotropic, *not* all invertible maps — the
containment argument is the correct one); the "128-vs-40 unfairness" (tested,
−0.05); reading H2 off `best_U` instead of span; four λ* patterns that died to
nulls.

# BACKUP B4 — Reference constants
InfoNCE floor ln 64 = 4.16 · d₂(15) = 3.47 sd · E[R²] null = 0.167 ·
H(R) = 3.91 bits at 15 shapes vs 3.32 at 10 · CKA "collapse" threshold 0.85
(**shown to be meaningless**)
