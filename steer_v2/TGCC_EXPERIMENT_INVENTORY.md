# Experiment inventory and code map (2026-12-17)

Branch `icml2027`, HEAD d7ae90e (+ the TGCC infrastructure commit). Infrastructure lives in `steer_v2/cluster/` and `steer_v2/tgcc/`. It is an isolated configuration on the same branch, not a fork: the scientific code is shared, so Jean Zay and TGCC cannot diverge.

## Where each component lives

| component | file(s) |
|---|---|
| STEER V1 (MultiBench) | `pareto_ssl/multibench/benchmark_multibench.py` (approach 5, `simplex_enc_decomp_R`), `pareto_ssl/networks.py` (`LoRADualLayer`, `LoRATransformerEncoder`) |
| STEER V1 probe and consensus | `pareto_ssl/multibench/probe.py`, `consensus_pick.py` (the paper's rule), `consensus_probe.sh` |
| STEER V2.0, synthetic (B_all, unified U1, exclusive routing, λ-weighting, CLUB, PaLoRA schedule, 15 preferences, sequential per-preference accumulation) | `steer_v2/exp08_steer_preference/train.py` (+ `common.py`) |
| STEER V2, real data (exclusive routing; per-preference accumulation with the graph released after each preference; one update per 15 preferences) | `steer_v2/exp31_real_world/train_mb_v2.py` (`step_accumulate`), `verify_mb_routing.py` |
| Synthetic data / mining | `steer_v2/exp07_final_benchmark/`, `exp14_datascale/`, `exp22_mined_positives/` (assets) |
| Original baselines (synthetic) | `steer_v2/exp30_synthetic_comparison/` (V1 code unchanged) |
| Information lower bounds, quality audit | `steer_v2/exp31a_quality_audit/quality_audit.py`, `exp28_steer_v2_reference/simplex_diagnostics.py` |
| Adapter ablations / gradients | `steer_v2/exp32_adapter_strength_and_interference/`, `exp31b_gradient_interaction/` |
| Experiment 33 | `steer_v2/exp33_real_world_audit/` (registry33, common33, downstream, encoder_diag, routing_audit, analyze_exp33) |
| Trackers | `steer_v2/STEER_V2_ICLR_Reviewer_Concern_Tracker.md`, `steer_v2/STEER_V2_vs_PaLoRA_novelty_and_positioning.md` (both kept unchanged) |

## Memory-efficient accumulation (recovered and inspected; real-data trainer)

`train_mb_v2.step_accumulate`, for each of the K preferences in turn:
1. **Forward:** `objective_terms` (forward at that preference; L_R, L_U1 and L_U2 weighted by λ).
2. **Routed gradients:** each term is passed to `autograd.grad` restricted to its permitted group, divided by K, and **added** into `.grad`. Without routing, there is one `backward` of the summed terms divided by K.
3. **Release:** the graph is dropped (`del terms`).

After the K preferences:
- **Updates:** clip, then **one** `opt.step()`. The CLUB critic gets its own single step per batch, on detached head outputs, before the encoder step.
- **Gradient coefficient:** the λ² adapter gradient coefficient arises from the chain rule. dW is linear in λ, and the loss weight is λ.
- **Checks:** verified exact against a joint graph by `verify_mb_routing.py`, re-run on TGCC in Tests 2–7. Memory per preference and per update is measured by `checks.py step`.
