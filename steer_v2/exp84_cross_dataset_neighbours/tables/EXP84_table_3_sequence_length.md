# Exp84: control of sequence length

Same length: batches made of samples of similar length. Last columns: difference of log length between neighbours, divided by that of random pairs (1 = no relation).

| Dataset | Model | Top-1 | Top-1, same length | B/V 1 | B/V 1, same length | B/V 2 | B/V 2, same length | Length difference, encoder 1 | 2 |
|---|---|---|---|---|---|---|---|---|---|
| MM-IMDb | P | 15.9 | 16.1 | 0.007 | 0.008 | 0.004 | 0.005 | 1.01 | 1.03 |
| MM-IMDb | A1 | 16.0 | 16.4 | 0.007 | 0.008 | 0.004 | 0.005 | 1.01 | 1.03 |
| MM-IMDb | 54E | 16.6 | 16.8 | 0.012 | 0.011 | 0.055 | 0.060 | 1.02 | 1.04 |
| MOSEI, ours | P | 3.4 | 3.1 | 0.012 | 0.016 | 0.017 | 0.019 | 0.96 | 1.00 |
| MOSEI, ours | A1 | 3.5 | 3.2 | 0.012 | 0.016 | 0.019 | 0.021 | 0.96 | 0.99 |
| MOSEI, ours | 54E | 3.1 | 3.0 | 0.024 | 0.028 | 0.050 | 0.052 | 0.97 | 0.99 |
| MOSEI, FactorCL pipeline | P | 54.7 | 6.7 | 0.109 | 0.040 | 0.102 | 0.038 | 0.31 | 0.41 |
| MOSEI, FactorCL pipeline | A1 | 54.5 | 6.2 | 0.119 | 0.043 | 0.107 | 0.039 | 0.29 | 0.39 |
| MOSEI, FactorCL pipeline | 54E | 25.5 | 4.7 | 0.234 | 0.028 | 0.244 | 0.025 | 0.22 | 0.32 |
| MOSEI, CoMM pipeline | P | 39.5 | 9.8 | 0.132 | 0.104 | 0.124 | 0.076 | 0.54 | 0.53 |
| MOSEI, CoMM pipeline | A1 | 42.1 | 10.0 | 0.109 | 0.099 | 0.115 | 0.088 | 0.52 | 0.50 |
| MOSEI, CoMM pipeline | 54E | 28.0 | 6.8 | 0.193 | 0.140 | 0.147 | 0.131 | 0.44 | 0.44 |
