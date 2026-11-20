# Single-λ-per-batch methods vs plain baselines

(Grid-based methods — simclr_grid_per_batch, hyper_lambda, and all their
no_smooth/no_div/hypenc/proj variants — deliberately excluded.)

| Group | Method | share | U_avg | dominance | FLOPs/step |
|---|---|---|---|---|---|
| baseline | factorcl_heads | 1.000 | 0.406 | 1.00 | 2.15 T |
| baseline | simclr_both | 0.603 | 0.331 | 0.00 | 1.96 T |
| baseline | comm | 0.667 | 0.215 | 0.00 | 2.68 T |
| baseline | factorcl | 0.861 | 0.215 | 0.00 | — |
| baseline | gmc | 0.859 | 0.159 | 0.00 | 1.34 T |
| baseline | clip | 1.000 | 0.123 | 0.00 | 0.98 T |
| single-λ | factorcl_warmup | 1.000 | 0.412 | 0.55 | 2.15 T |
| single-λ | simclr_single_per_batch | 1.000 | 0.370 | 0.45 | 1.96 T |
