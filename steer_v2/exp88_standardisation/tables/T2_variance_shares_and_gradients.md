# Share of variance explained by the other modality, and gradients on the base weights

B/V is the kernel estimate used by the penalty, not mutual information; W/V = 1 - B/V. Gradient norms on the base weights at the end of training, before multiplication by gamma. For P and A1 the penalty is only measured, never trained. Mean of three seeds.

| Dataset | Model | B/V, R | B/V, own | B/V, other | B/V, C | Acquisition, R | Penalty, R | Acquisition, own | Penalty, own |
|---|---|---|---|---|---|---|---|---|---|
| TriFeature | P (plain), enc. 1 | 0.18 | 0.18 | 0.18 | 0.18 | 2.9e+00 | 6.2e-01 | 4.6e+00 | 6.2e-01 |
| TriFeature | P (plain), enc. 2 | 0.12 | 0.12 | 0.12 | 0.12 | 2.1e+00 | 1.4e+00 | 2.4e+00 | 1.4e+00 |
| TriFeature | P-Std, enc. 1 | 0.11 | 0.11 | 0.11 | 0.11 | 3.0e+00 | 4.2e-01 | 4.4e+00 | 4.2e-01 |
| TriFeature | P-Std, enc. 2 | 0.09 | 0.09 | 0.09 | 0.09 | 2.4e+00 | 9.3e-01 | 2.0e+00 | 9.3e-01 |
| TriFeature | A1, enc. 1 | 0.23 | 0.15 | 0.15 | 0.17 | 2.6e+00 | 7.9e-01 | 4.4e+00 | 5.9e-01 |
| TriFeature | A1, enc. 2 | 0.15 | 0.09 | 0.10 | 0.11 | 2.0e+00 | 1.8e+00 | 1.7e+00 | 1.1e+00 |
| TriFeature | A1-PrefStd, enc. 1 | 0.15 | 0.09 | 0.09 | 0.11 | 2.5e+00 | 5.5e-01 | 4.1e+00 | 3.7e-01 |
| TriFeature | A1-PrefStd, enc. 2 | 0.12 | 0.08 | 0.08 | 0.09 | 2.0e+00 | 9.4e-01 | 1.5e+00 | 6.1e-01 |
| TriFeature | 54E, enc. 1 | 0.97 | 0.00 | 0.52 | 0.03 | 6.9e+00 | 4.8e-02 | 5.1e+00 | 1.2e-01 |
| TriFeature | 54E, enc. 2 | 0.94 | 0.00 | 0.44 | 0.09 | 2.3e+00 | 6.8e-02 | 2.1e+00 | 1.9e-01 |
| TriFeature | 54E-FixedStd, enc. 1 | 0.16 | 0.01 | 0.03 | 0.05 | 3.5e+00 | 8.1e-02 | 1.3e+01 | 4.4e-02 |
| TriFeature | 54E-FixedStd, enc. 2 | 0.10 | 0.01 | 0.03 | 0.07 | 7.5e-01 | 1.6e-02 | 5.8e+00 | 4.0e-02 |
| TriFeature | 54E-PrefStd, enc. 1 | 0.94 | 0.01 | 0.03 | 0.13 | 3.4e+00 | 3.9e-01 | 4.3e+00 | 9.0e-02 |
| TriFeature | 54E-PrefStd, enc. 2 | 0.94 | 0.00 | 0.59 | 0.08 | 9.6e-01 | 5.9e-03 | 1.7e+00 | 1.4e-01 |
| MM-IMDb | P (plain), enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 5.1e+00 | 7.0e-02 | 3.2e+00 | 7.0e-02 |
| MM-IMDb | P (plain), enc. 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.6e+01 | 5.4e-02 | 7.0e-01 | 5.4e-02 |
| MM-IMDb | P-Std, enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 3.4e+00 | 4.1e-02 | 2.2e+00 | 4.1e-02 |
| MM-IMDb | P-Std, enc. 2 | 0.00 | 0.00 | 0.00 | 0.00 | 9.1e+00 | 3.6e-02 | 5.0e-01 | 3.6e-02 |
| MM-IMDb | A1, enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 5.2e+00 | 7.0e-02 | 3.2e+00 | 7.0e-02 |
| MM-IMDb | A1, enc. 2 | 0.00 | 0.01 | 0.00 | 0.00 | 1.6e+01 | 5.8e-02 | 4.8e-01 | 1.0e-01 |
| MM-IMDb | A1-PrefStd, enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 3.4e+00 | 4.0e-02 | 2.2e+00 | 4.2e-02 |
| MM-IMDb | A1-PrefStd, enc. 2 | 0.00 | 0.00 | 0.00 | 0.00 | 9.7e+00 | 3.8e-02 | 3.7e-01 | 6.5e-02 |
| MM-IMDb | 54E, enc. 1 | 0.23 | 0.00 | 0.06 | 0.01 | 7.4e+00 | 8.0e-01 | 3.5e+00 | 8.5e-02 |
| MM-IMDb | 54E, enc. 2 | 0.16 | -0.00 | 0.05 | 0.06 | 1.7e+01 | 1.0e+00 | 5.6e-01 | 2.6e-01 |
| MM-IMDb | 54E-FixedStd, enc. 1 | 0.05 | 0.00 | 0.02 | 0.02 | 3.2e+00 | 2.6e-01 | 2.4e+00 | 1.4e-01 |
| MM-IMDb | 54E-FixedStd, enc. 2 | 0.04 | 0.00 | 0.02 | 0.02 | 4.4e+00 | 1.9e-01 | 7.3e-01 | 1.7e-01 |
| MM-IMDb | 54E-PrefStd, enc. 1 | 0.13 | 0.00 | 0.01 | 0.04 | 4.4e+00 | 2.0e+00 | 2.4e+00 | 4.2e-02 |
| MM-IMDb | 54E-PrefStd, enc. 2 | 0.02 | 0.00 | 0.02 | 0.01 | 9.6e+00 | 9.5e-02 | 3.7e-01 | 2.0e-01 |
| AV-MNIST | P (plain), enc. 1 | 0.02 | 0.02 | 0.02 | 0.02 | 1.1e+00 | 7.4e-02 | 1.6e+00 | 7.4e-02 |
| AV-MNIST | P (plain), enc. 2 | 0.01 | 0.01 | 0.01 | 0.01 | 2.2e+00 | 9.9e-02 | 1.3e+00 | 9.9e-02 |
| AV-MNIST | P-Std, enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 7.9e-01 | 5.4e-02 | 1.0e+00 | 5.4e-02 |
| AV-MNIST | P-Std, enc. 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.9e+00 | 6.8e-02 | 9.5e-01 | 6.8e-02 |
| AV-MNIST | A1, enc. 1 | 0.02 | 0.01 | 0.01 | 0.02 | 9.5e-01 | 7.1e-02 | 1.4e+00 | 6.9e-02 |
| AV-MNIST | A1, enc. 2 | 0.01 | 0.01 | 0.01 | 0.01 | 2.1e+00 | 9.7e-02 | 1.1e+00 | 9.2e-02 |
| AV-MNIST | A1-PrefStd, enc. 1 | 0.01 | 0.01 | 0.01 | 0.01 | 6.6e-01 | 5.1e-02 | 8.6e-01 | 4.8e-02 |
| AV-MNIST | A1-PrefStd, enc. 2 | 0.00 | 0.00 | 0.00 | 0.00 | 1.8e+00 | 6.7e-02 | 8.5e-01 | 6.1e-02 |
| AV-MNIST | 54E, enc. 1 | 0.08 | 0.01 | 0.01 | 0.02 | 9.9e-01 | 2.6e-01 | 1.4e+00 | 8.0e-02 |
| AV-MNIST | 54E, enc. 2 | 0.06 | 0.00 | 0.00 | 0.01 | 2.3e+00 | 6.8e-01 | 1.9e+00 | 9.1e-02 |
| AV-MNIST | 54E-FixedStd, enc. 1 | 0.04 | 0.01 | 0.01 | 0.02 | 6.9e-01 | 2.7e-01 | 9.5e-01 | 8.0e-02 |
| AV-MNIST | 54E-FixedStd, enc. 2 | 0.02 | 0.00 | 0.00 | 0.01 | 2.1e+00 | 8.5e-01 | 1.4e+00 | 5.3e-01 |
| AV-MNIST | 54E-PrefStd, enc. 1 | 0.06 | 0.01 | 0.01 | 0.02 | 4.6e-01 | 2.7e-01 | 8.1e-01 | 5.0e-02 |
| AV-MNIST | 54E-PrefStd, enc. 2 | 0.06 | 0.00 | 0.01 | 0.02 | 1.7e+00 | 5.3e-01 | 9.4e-01 | 1.2e-01 |
