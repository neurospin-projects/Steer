# Exp83: error of the learned decomposition over the 16 preferences

Against the exact share of shape. The error on W/V has the same size as the error on B/V. Relative error where the exact B/V is above 0.05.

| Outputs | Kernel | Model | Encoder | Exact B/V, mean | Abs. error, true neighbours | Abs. error, learned | Largest | Relative error, learned | Spearman over preferences, per seed |
|---|---|---|---|---|---|---|---|---|---|
| normalised | Linear | P | 1 | 0.388 | 0.002 | 0.037 | 0.042 | 10 % | – |
| normalised | Linear | P | 2 | 0.255 | 0.003 | 0.026 | 0.029 | 10 % | – |
| normalised | Linear | A1 | 1 | 0.371 | 0.003 | 0.035 | 0.043 | 10 % | 1.00 (1.00 to 1.00) |
| normalised | Linear | A1 | 2 | 0.244 | 0.004 | 0.026 | 0.037 | 10 % | 1.00 (1.00 to 1.00) |
| normalised | Linear | 54E | 1 | 0.432 | 0.002 | 0.013 | 0.029 | 4 % | 1.00 (1.00 to 1.00) |
| normalised | Linear | 54E | 2 | 0.423 | 0.003 | 0.025 | 0.065 | 6 % | 1.00 (1.00 to 1.00) |
| normalised | Linear | Exp70 | 1 | 0.613 | 0.001 | 0.024 | 0.040 | 5 % | 1.00 (1.00 to 1.00) |
| normalised | Linear | Exp70 | 2 | 0.579 | 0.002 | 0.050 | 0.098 | 9 % | 1.00 (0.99 to 1.00) |
| normalised | Linear | Exp71 | 1 | 0.570 | 0.002 | 0.020 | 0.027 | 3 % | 0.99 (0.99 to 0.99) |
| normalised | Linear | Exp71 | 2 | 0.735 | 0.001 | 0.052 | 0.086 | 7 % | 0.96 (0.95 to 0.97) |
| normalised | Gaussian | P | 1 | 0.148 | 0.002 | 0.016 | 0.017 | 11 % | – |
| normalised | Gaussian | P | 2 | 0.097 | 0.002 | 0.010 | 0.011 | 11 % | – |
| normalised | Gaussian | A1 | 1 | 0.140 | 0.002 | 0.015 | 0.020 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Gaussian | A1 | 2 | 0.091 | 0.002 | 0.010 | 0.015 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Gaussian | 54E | 1 | 0.397 | 0.001 | 0.012 | 0.030 | 3 % | 1.00 (1.00 to 1.00) |
| normalised | Gaussian | 54E | 2 | 0.389 | 0.001 | 0.023 | 0.069 | 6 % | 1.00 (1.00 to 1.00) |
| normalised | Gaussian | Exp70 | 1 | 0.372 | 0.001 | 0.016 | 0.039 | 5 % | 1.00 (1.00 to 1.00) |
| normalised | Gaussian | Exp70 | 2 | 0.382 | 0.001 | 0.037 | 0.107 | 11 % | 0.99 (0.99 to 1.00) |
| normalised | Gaussian | Exp71 | 1 | 0.267 | 0.002 | 0.012 | 0.016 | 4 % | 0.99 (0.99 to 1.00) |
| normalised | Gaussian | Exp71 | 2 | 0.431 | 0.001 | 0.034 | 0.063 | 8 % | 0.99 (0.97 to 1.00) |
| normalised | Squared | P | 1 | 0.251 | 0.003 | 0.027 | 0.029 | 11 % | – |
| normalised | Squared | P | 2 | 0.160 | 0.002 | 0.017 | 0.018 | 11 % | – |
| normalised | Squared | A1 | 1 | 0.238 | 0.003 | 0.025 | 0.033 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Squared | A1 | 2 | 0.152 | 0.003 | 0.017 | 0.025 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Squared | 54E | 1 | 0.412 | 0.001 | 0.013 | 0.029 | 3 % | 1.00 (1.00 to 1.00) |
| normalised | Squared | 54E | 2 | 0.413 | 0.001 | 0.024 | 0.065 | 6 % | 1.00 (1.00 to 1.00) |
| normalised | Squared | Exp70 | 1 | 0.590 | 0.001 | 0.023 | 0.040 | 5 % | 1.00 (1.00 to 1.00) |
| normalised | Squared | Exp70 | 2 | 0.565 | 0.002 | 0.049 | 0.099 | 9 % | 1.00 (0.99 to 1.00) |
| normalised | Squared | Exp71 | 1 | 0.521 | 0.002 | 0.019 | 0.026 | 4 % | 0.99 (0.99 to 1.00) |
| normalised | Squared | Exp71 | 2 | 0.667 | 0.001 | 0.050 | 0.083 | 7 % | 0.98 (0.96 to 0.99) |
| normalised | Composite (54E) | P | 1 | 0.204 | 0.002 | 0.022 | 0.024 | 11 % | – |
| normalised | Composite (54E) | P | 2 | 0.131 | 0.002 | 0.014 | 0.015 | 11 % | – |
| normalised | Composite (54E) | A1 | 1 | 0.194 | 0.002 | 0.021 | 0.027 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Composite (54E) | A1 | 2 | 0.124 | 0.002 | 0.014 | 0.020 | 11 % | 1.00 (1.00 to 1.00) |
| normalised | Composite (54E) | 54E | 1 | 0.404 | 0.001 | 0.013 | 0.030 | 3 % | 1.00 (1.00 to 1.00) |
| normalised | Composite (54E) | 54E | 2 | 0.399 | 0.001 | 0.024 | 0.068 | 6 % | 1.00 (1.00 to 1.00) |
| normalised | Composite (54E) | Exp70 | 1 | 0.406 | 0.001 | 0.017 | 0.039 | 5 % | 1.00 (1.00 to 1.00) |
| normalised | Composite (54E) | Exp70 | 2 | 0.416 | 0.001 | 0.041 | 0.107 | 11 % | 1.00 (0.99 to 1.00) |
| normalised | Composite (54E) | Exp71 | 1 | 0.372 | 0.002 | 0.015 | 0.020 | 4 % | 1.00 (0.99 to 1.00) |
| normalised | Composite (54E) | Exp71 | 2 | 0.547 | 0.001 | 0.042 | 0.072 | 8 % | 0.98 (0.96 to 0.99) |
| not normalised | Linear | P | 1 | 0.322 | 0.002 | 0.032 | 0.037 | 10 % | – |
| not normalised | Linear | P | 2 | 0.220 | 0.001 | 0.025 | 0.027 | 12 % | – |
| not normalised | Linear | A1 | 1 | 0.310 | 0.003 | 0.031 | 0.041 | 10 % | 1.00 (1.00 to 1.00) |
| not normalised | Linear | A1 | 2 | 0.215 | 0.002 | 0.026 | 0.037 | 12 % | 1.00 (1.00 to 1.00) |
| not normalised | Linear | 54E | 1 | 0.346 | 0.003 | 0.020 | 0.058 | 5 % | 1.00 (1.00 to 1.00) |
| not normalised | Linear | 54E | 2 | 0.298 | 0.002 | 0.019 | 0.057 | 6 % | 0.99 (0.97 to 1.00) |
| not normalised | Linear | Exp70 | 1 | 0.364 | 0.003 | 0.015 | 0.051 | 4 % | 0.99 (0.99 to 1.00) |
| not normalised | Linear | Exp70 | 2 | 0.288 | 0.002 | 0.032 | 0.090 | 10 % | 0.97 (0.94 to 0.99) |
| not normalised | Linear | Exp71 | 1 | 0.477 | 0.002 | 0.016 | 0.027 | 3 % | 1.00 (1.00 to 1.00) |
| not normalised | Linear | Exp71 | 2 | 0.680 | 0.001 | 0.048 | 0.087 | 7 % | 0.94 (0.92 to 0.96) |
| not normalised | Gaussian | P | 1 | 0.128 | 0.001 | 0.013 | 0.014 | 10 % | – |
| not normalised | Gaussian | P | 2 | 0.098 | 0.001 | 0.010 | 0.011 | 10 % | – |
| not normalised | Gaussian | A1 | 1 | 0.122 | 0.001 | 0.012 | 0.017 | 10 % | 1.00 (1.00 to 1.00) |
| not normalised | Gaussian | A1 | 2 | 0.089 | 0.001 | 0.010 | 0.020 | 11 % | 1.00 (1.00 to 1.00) |
| not normalised | Gaussian | 54E | 1 | 0.048 | 0.000 | 0.002 | 0.010 | 4 % | 1.00 (1.00 to 1.00) |
| not normalised | Gaussian | 54E | 2 | 0.066 | 0.001 | 0.005 | 0.021 | 8 % | 1.00 (0.99 to 1.00) |
| not normalised | Gaussian | Exp70 | 1 | 0.097 | 0.001 | 0.006 | 0.018 | 7 % | 1.00 (0.99 to 1.00) |
| not normalised | Gaussian | Exp70 | 2 | 0.091 | 0.001 | 0.011 | 0.054 | 12 % | 1.00 (1.00 to 1.00) |
| not normalised | Gaussian | Exp71 | 1 | 0.183 | 0.001 | 0.008 | 0.016 | 4 % | 1.00 (1.00 to 1.00) |
| not normalised | Gaussian | Exp71 | 2 | 0.309 | 0.001 | 0.026 | 0.066 | 8 % | 1.00 (1.00 to 1.00) |
| not normalised | Squared | P | 1 | 0.149 | 0.002 | 0.016 | 0.019 | 11 % | – |
| not normalised | Squared | P | 2 | 0.112 | 0.000 | 0.014 | 0.016 | 13 % | – |
| not normalised | Squared | A1 | 1 | 0.148 | 0.003 | 0.017 | 0.028 | 11 % | 1.00 (1.00 to 1.00) |
| not normalised | Squared | A1 | 2 | 0.111 | 0.001 | 0.015 | 0.023 | 14 % | 1.00 (1.00 to 1.00) |
| not normalised | Squared | 54E | 1 | 0.274 | 0.004 | 0.019 | 0.056 | 6 % | 0.99 (0.98 to 1.00) |
| not normalised | Squared | 54E | 2 | 0.275 | 0.002 | 0.017 | 0.050 | 7 % | 1.00 (0.99 to 1.00) |
| not normalised | Squared | Exp70 | 1 | 0.295 | 0.005 | 0.011 | 0.039 | 3 % | 0.99 (0.99 to 1.00) |
| not normalised | Squared | Exp70 | 2 | 0.260 | 0.002 | 0.028 | 0.077 | 10 % | 0.98 (0.97 to 0.99) |
| not normalised | Squared | Exp71 | 1 | 0.356 | 0.002 | 0.013 | 0.026 | 4 % | 1.00 (1.00 to 1.00) |
| not normalised | Squared | Exp71 | 2 | 0.552 | 0.001 | 0.039 | 0.081 | 7 % | 0.96 (0.95 to 0.96) |
| not normalised | Composite (54E) | P | 1 | 0.149 | 0.002 | 0.016 | 0.019 | 11 % | – |
| not normalised | Composite (54E) | P | 2 | 0.112 | 0.000 | 0.014 | 0.016 | 13 % | – |
| not normalised | Composite (54E) | A1 | 1 | 0.148 | 0.003 | 0.017 | 0.028 | 11 % | 1.00 (1.00 to 1.00) |
| not normalised | Composite (54E) | A1 | 2 | 0.111 | 0.001 | 0.015 | 0.023 | 14 % | 1.00 (1.00 to 1.00) |
| not normalised | Composite (54E) | 54E | 1 | 0.274 | 0.004 | 0.019 | 0.056 | 6 % | 0.99 (0.98 to 1.00) |
| not normalised | Composite (54E) | 54E | 2 | 0.275 | 0.002 | 0.017 | 0.050 | 7 % | 1.00 (0.99 to 1.00) |
| not normalised | Composite (54E) | Exp70 | 1 | 0.295 | 0.005 | 0.011 | 0.039 | 3 % | 0.99 (0.99 to 1.00) |
| not normalised | Composite (54E) | Exp70 | 2 | 0.260 | 0.002 | 0.028 | 0.077 | 10 % | 0.98 (0.97 to 0.99) |
| not normalised | Composite (54E) | Exp71 | 1 | 0.356 | 0.002 | 0.013 | 0.026 | 4 % | 1.00 (1.00 to 1.00) |
| not normalised | Composite (54E) | Exp71 | 2 | 0.552 | 0.001 | 0.039 | 0.081 | 7 % | 0.96 (0.95 to 0.96) |
