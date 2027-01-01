**Sensitivity to bandwidth, shuffled reference and wrong neighbours (128 images)**

|Condition|Estimator|A1 enc. 1 error|A1 enc. 1 Spearman|A1 enc. 2 error|A1 enc. 2 Spearman|54E enc. 1 error|54E enc. 1 Spearman|54E enc. 2 error|54E enc. 2 Spearman|
|---|---|---|---|---|---|---|---|---|---|
|bandwidth, 0.015625|projection|0.237|-0.69|0.466|0.84|0.407|0.72|0.553|0.84|
|bandwidth, 0.015625|graph+|0.019|0.70|0.100|0.91|0.175|0.72|0.186|0.87|
|bandwidth, 0.03125|projection|0.131|-0.42|0.292|0.85|0.334|0.69|0.484|0.85|
|bandwidth, 0.03125|graph+|0.008|0.91|0.092|0.91|0.101|0.75|0.188|0.89|
|bandwidth, 0.0625|projection|0.066|-0.37|0.211|0.86|0.261|0.68|0.421|0.86|
|bandwidth, 0.0625|graph+|0.034|0.90|0.117|0.91|0.111|0.84|0.229|0.85|
|bandwidth, 0.125|projection|0.046|-0.11|0.176|0.88|0.237|0.72|0.396|0.87|
|bandwidth, 0.125|graph+|0.162|0.77|0.203|-0.64|0.160|0.84|0.281|0.75|
|bandwidth, 0.25|projection|0.052|0.36|0.115|0.97|0.160|0.82|0.362|0.83|
|bandwidth, 0.25|graph+|0.281|0.75|0.293|-0.77|0.177|0.87|0.308|0.73|
|shuffled, 128|projection|0.372|-0.23|0.659|0.76|0.396|0.83|0.603|0.71|
|shuffled, 128|graph+|0.133|0.15|0.359|-0.26|0.279|0.22|0.330|0.50|
|oracle random, 0|projection|0.048|-0.56|0.191|0.87|0.255|0.66|0.315|0.72|
|oracle random, 0|graph+|0.011|0.78|0.072|0.91|0.088|0.82|0.102|0.86|
|oracle private, 0|projection|0.048|-0.56|0.191|0.87|0.255|0.66|0.315|0.72|
|oracle private, 0|graph+|0.011|0.78|0.072|0.91|0.088|0.82|0.102|0.86|
|learned random, 0|projection|0.061|-0.30|0.211|0.86|0.265|0.68|0.421|0.87|
|learned random, 0|graph+|0.030|0.89|0.116|0.85|0.116|0.84|0.228|0.85|
|learned private, 0|projection|0.061|-0.30|0.211|0.86|0.265|0.68|0.421|0.87|
|learned private, 0|graph+|0.030|0.89|0.116|0.85|0.116|0.84|0.228|0.85|
|oracle random, 0.1|projection|0.048|-0.56|0.192|0.87|0.243|0.66|0.350|0.79|
|oracle random, 0.1|graph+|0.070|0.83|0.120|0.89|0.152|0.84|0.252|0.76|
|oracle private, 0.1|projection|0.057|-0.61|0.210|0.86|0.255|0.65|0.374|0.84|
|oracle private, 0.1|graph+|0.116|0.91|0.201|0.90|0.238|0.82|0.436|0.86|
|learned random, 0.1|projection|0.062|-0.30|0.206|0.86|0.262|0.68|0.421|0.86|
|learned random, 0.1|graph+|0.101|0.79|0.158|-0.21|0.160|0.83|0.273|0.74|
|learned private, 0.1|projection|0.072|-0.47|0.230|0.86|0.273|0.68|0.435|0.86|
|learned private, 0.1|graph+|0.149|0.82|0.254|0.91|0.250|0.81|0.464|0.86|
|oracle random, 0.25|projection|0.052|-0.53|0.194|0.87|0.256|0.65|0.399|0.84|
|oracle random, 0.25|graph+|0.178|0.77|0.190|-0.55|0.181|0.85|0.301|0.73|
|oracle private, 0.25|projection|0.085|-0.68|0.262|0.85|0.292|0.64|0.445|0.85|
|oracle private, 0.25|graph+|0.324|0.72|0.479|0.82|0.353|0.82|0.592|0.84|
|learned random, 0.25|projection|0.066|-0.00|0.200|0.87|0.269|0.73|0.424|0.88|
|learned random, 0.25|graph+|0.197|0.75|0.221|-0.70|0.184|0.85|0.315|0.74|
|learned private, 0.25|projection|0.107|-0.58|0.285|0.84|0.306|0.73|0.472|0.85|
|learned private, 0.25|graph+|0.348|0.69|0.533|0.82|0.358|0.80|0.603|0.81|
|oracle random, 0.5|projection|0.133|0.60|0.262|0.89|0.303|0.82|0.481|0.78|
|oracle random, 0.5|graph+|0.316|0.75|0.305|-0.77|0.214|0.86|0.350|0.73|
|oracle private, 0.5|projection|0.207|-0.19|0.502|0.78|0.314|0.85|0.583|0.79|
|oracle private, 0.5|graph+|0.489|0.65|0.716|0.70|0.347|0.71|0.643|0.68|
|learned random, 0.5|projection|0.056|0.88|0.181|0.76|0.246|0.81|0.410|0.77|
|learned random, 0.5|graph+|0.321|0.75|0.326|-0.79|0.215|0.86|0.367|0.74|
|learned private, 0.5|projection|0.194|0.17|0.464|0.79|0.298|0.85|0.558|0.75|
|learned private, 0.5|graph+|0.489|0.65|0.724|0.64|0.348|0.71|0.645|0.68|
|oracle random, 0.75|projection|0.059|0.15|0.180|0.62|0.132|0.79|0.311|0.73|
|oracle random, 0.75|graph+|0.396|0.75|0.426|-0.80|0.251|0.90|0.407|0.74|
|oracle private, 0.75|projection|0.022|0.47|0.293|0.78|0.194|0.88|0.375|0.68|
|oracle private, 0.75|graph+|0.224|0.60|0.537|0.71|0.270|0.78|0.573|0.71|
|learned random, 0.75|projection|nan|nan|nan|nan|nan|nan|nan|nan|
|learned random, 0.75|graph+|0.395|0.75|0.444|-0.81|0.256|0.88|0.425|0.74|
|learned private, 0.75|projection|0.022|0.47|0.283|0.77|0.189|0.89|0.361|0.67|
|learned private, 0.75|graph+|0.209|0.58|0.527|0.74|0.270|0.79|0.570|0.71|
|oracle random, 1|projection|0.032|0.11|0.252|0.71|0.111|0.76|0.340|0.71|
|oracle random, 1|graph+|0.201|0.31|0.464|-0.22|0.341|-0.69|0.407|-0.09|
|oracle private, 1|projection|0.043|0.17|0.271|0.82|0.174|0.88|0.336|0.72|
|oracle private, 1|graph+|0.125|-0.64|0.215|0.82|0.385|-0.62|0.361|-0.43|
|learned random, 1|projection|nan|nan|nan|nan|nan|nan|nan|nan|
|learned random, 1|graph+|0.208|-0.02|0.487|0.16|0.336|-0.30|0.426|0.06|
|learned private, 1|projection|0.045|0.23|0.267|0.82|0.171|0.88|0.329|0.73|
|learned private, 1|graph+|0.125|-0.66|0.216|0.82|0.384|-0.62|0.360|-0.33|
