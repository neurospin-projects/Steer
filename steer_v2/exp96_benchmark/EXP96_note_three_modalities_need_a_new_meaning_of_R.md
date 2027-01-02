# EXP96 note: three modalities need a new meaning of R

Feasibility study only. Nothing was trained. Written 2027-01-02.

## Answer
A four-coordinate preference `(l_R, l_U1, l_U2, l_U3)` is a natural extension **if R means "predictable from the other modalities taken together"**. It is not "shared by all three". The two-modality formulation cannot separate what all three share from what only two share, and no choice of reference graph repairs that. Recommendation: not before submission; one paragraph of future work.

## What extends exactly
For encoder i, let j and k be the two other modalities and r_j, r_k their detached references. The law of total variance holds for any conditioning variable, so with the pair (r_j, r_k):

V(h_i) = E[Var(h_i | r_j, r_k)] + Var(E[h_i | r_j, r_k]) = W_i + B_i.

- W_i: variation left when both other modalities are fixed. This is the right notion of unique: it excludes what either one predicts.
- B_i: variation predictable from the pair.
- Penalty unchanged: `gamma_i [l_R W_i + l_Ui B_i] / V_i`, one term per encoder.
- Gradient routing unchanged: `L_R` reaches the R adapters of the three encoders, `L_Ui` the U adapters of encoder i.
- Each encoder sees only `(l_R, l_Ui)`. With steps of 1/4 the simplex has 35 points but only **15 different pairs per encoder**, the same number as today.

## What does not extend
| Problem | Why | Consequence |
|---|---|---|
| Shared by all three against shared by two | B_i for (r_j, r_k) contains both. Splitting it as Var(E[h given r_j]) plus a remainder depends on the order of j and k. The part predictable from j *and* from k is a redundancy, and total variance does not define it (the known problem of PID) | R must be described as "predictable from the others", never "globally shared" |
| A wrong shortcut: conditioning on one modality at a time | W_i given r_j alone keeps what i shares with k | it would present pairwise shared content as unique |
| Shared loss | the sum of three pairwise contrastive losses rewards pairwise and common content alike | no term isolates the common part |
| Synergy | content visible only when two modalities are seen together is in neither loss; each encoder sees one modality | same limit as with two modalities |
| Conditional negatives | the kernel on the pair is a product: if each kernel keeps a fraction f of the batch, the product keeps about f² when the references are independent | fewer effective negatives in a batch of 128; the calibration must target the product, or the batch must grow |
| Neighbours for W_i | neighbours in the joint space of two references are farther away | W_i biased upwards, B_i downwards |
| Pair-specific preferences | would need coordinates for 12, 13, 23 and 123: 7 in all | 210 points with steps of 1/4; not usable |

## Cost
Encoder passes grow from 2 to 3, with the same 15 pairs each: about 1.5 times the time of a two-modality run on equal encoders. References, heads (r, u for each modality: 6) and losses (3 pairs) add little. The measured cost of the two-modality runs on Vision & Touch is in the Exp96 report. Evaluation: 36 preferences instead of 16.

Code: loss and routing (obj53), references and calibration (train53), data, heads, the simplex and the consensus rules, which are written for a triangle. The consensus needs agreement before any change, as the selection method is frozen.

## What would have to be shown first
1. A synthetic set with four controlled factors: one common to three modalities, one common to two only, one unique to each. Without it, no statement on separation is possible.
2. On it, W_i must ignore the pairwise factor. This is the test that fails with one-at-a-time conditioning.
3. Only then Vision & Touch (image, force, proprioception) and UR-FUNNY (vision, text, audio).
