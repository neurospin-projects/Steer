# Exp84: neighbours with the same label

TriFeature: shape. AV-MNIST: the digit (on AV-MNIST the image and the sound of a pair show the same digit in 44 % of the pairs only, Exp72). Purity: weight of the learned neighbours on images with the same label.

| Dataset | Model | Encoder | Purity, learned | Purity, random | B/V, neighbours with the same label | B/V, learned neighbours |
|---|---|---|---|---|---|---|
| TriFeature | P | 1 | 0.887 | 0.066 | 0.202 (0.202, 0.206, 0.198) | 0.182 (0.184, 0.184, 0.180) |
| TriFeature | P | 2 | 0.848 | 0.066 | 0.133 (0.134, 0.131, 0.134) | 0.117 (0.119, 0.114, 0.118) |
| TriFeature | A1 | 1 | 0.882 | 0.066 | 0.189 (0.184, 0.198, 0.185) | 0.171 (0.166, 0.179, 0.167) |
| TriFeature | A1 | 2 | 0.841 | 0.066 | 0.127 (0.124, 0.130, 0.128) | 0.111 (0.109, 0.113, 0.112) |
| TriFeature | 54E | 1 | 0.911 | 0.066 | 0.033 (0.036, 0.030, 0.034) | 0.032 (0.035, 0.029, 0.031) |
| TriFeature | 54E | 2 | 0.794 | 0.066 | 0.099 (0.097, 0.103, 0.098) | 0.090 (0.090, 0.093, 0.088) |
| AV-MNIST | P | 1 | 0.181 | 0.101 | 0.167 (0.164, 0.163, 0.174) | 0.016 (0.016, 0.015, 0.016) |
| AV-MNIST | P | 2 | 0.459 | 0.100 | 0.014 (0.014, 0.014, 0.014) | 0.006 (0.005, 0.005, 0.006) |
| AV-MNIST | A1 | 1 | 0.183 | 0.102 | 0.167 (0.166, 0.162, 0.174) | 0.015 (0.015, 0.014, 0.017) |
| AV-MNIST | A1 | 2 | 0.458 | 0.100 | 0.015 (0.014, 0.015, 0.015) | 0.006 (0.005, 0.006, 0.006) |
| AV-MNIST | 54E | 1 | 0.182 | 0.102 | 0.206 (0.204, 0.214, 0.199) | 0.022 (0.023, 0.022, 0.021) |
| AV-MNIST | 54E | 2 | 0.461 | 0.100 | 0.023 (0.022, 0.020, 0.025) | 0.012 (0.010, 0.010, 0.016) |
