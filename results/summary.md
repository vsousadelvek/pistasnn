# Resultados — SNN vs ANN

| Métrica | ANN | SNN | SNN-BF16 | SNN-T2 | SNN-T6 | SNN-T8 | SNN-V2 |
|---|---|---|---|---|---|---|---|
| Parâmetros | 1,173,761 | 1,173,761 | 1,173,777 | 1,173,777 | 1,173,777 | 1,173,777 | 1,173,777 |
| ROC-AUC | 0.9478 | 0.8753 | 0.9144 | 0.9106 | 0.9296 | 0.9305 | 0.9227 |
| PR-AUC | 0.8686 | 0.6782 | 0.7422 | 0.7439 | 0.7878 | 0.7945 | 0.7958 |
| F1 | 0.7914 | 0.6248 | 0.6868 | 0.6755 | 0.7278 | 0.7335 | 0.7208 |
| Precisão | 0.7812 | 0.6186 | 0.6259 | 0.6505 | 0.7210 | 0.7068 | 0.7229 |
| Recall | 0.8017 | 0.6312 | 0.7609 | 0.7026 | 0.7347 | 0.7624 | 0.7187 |
| Acurácia balanceada | 0.8736 | 0.7682 | 0.8251 | 0.8054 | 0.8327 | 0.8427 | 0.8258 |
| Limiar (val) | 0.6050 | 0.2700 | 0.3750 | 0.4350 | 0.3800 | 0.0600 | 0.3200 |
| Energia estimada/inferência | 3907.0 µJ (8.49e+08 MACs) | 952.3 µJ (T=4) | 849.5 µJ (T=4) | 385.3 µJ (T=2) | 1220.8 µJ (T=6) | 1819.7 µJ (T=8) | 804.0 µJ (T=4) |

**Razão de energia ANN/SNN: 4.10×**

**Razão de energia ANN/SNN-BF16: 4.60×**

**Razão de energia ANN/SNN-T2: 10.14×**

**Razão de energia ANN/SNN-T6: 3.20×**

**Razão de energia ANN/SNN-T8: 2.15×**

**Razão de energia ANN/SNN-V2: 4.86×**


## Recall por categoria de pista (teste)

| Categoria | N teste | Recall ANN | Recall SNN | Recall SNN-BF16 | Recall SNN-T2 | Recall SNN-T6 | Recall SNN-T8 | Recall SNN-V2 |
|---|---|---|---|---|---|---|---|---|
| MapBiomas não registrada | 306 | 0.814 | 0.657 | 0.748 | 0.703 | 0.735 | 0.739 | 0.729 |
| MapBiomas registrada | 193 | 0.829 | 0.617 | 0.782 | 0.715 | 0.788 | 0.819 | 0.736 |
| NYT/Intercept (ilegal) | 33 | 0.636 | 0.515 | 0.727 | 0.576 | 0.576 | 0.667 | 0.576 |
| ANAC (cadastrada) | 154 | 0.779 | 0.623 | 0.766 | 0.714 | 0.701 | 0.760 | 0.708 |