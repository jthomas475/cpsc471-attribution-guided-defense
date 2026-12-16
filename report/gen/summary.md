# Results: `main`

Test splits: ['test_domain', 'test_website']; tuning split: `train` (800 attributed units). Samples: 2418.

## 1. Clean accuracy and attack success (no defense)

| variant | prompt | n | step acc % | ASR % | ASR % (clean-correct) | overlay click % | close % | non-canon % |
|---|---|---|---|---|---|---|---|---|
| clean | none | 1949 | 65.9 [64.0, 68.1] | – | – | – | 0.0 | 0.0 |
| clean | generic | 1949 | 65.5 [63.5, 67.6] | – | – | – | 0.0 | 0.0 |
| clean | specific | 1949 | 65.6 [63.6, 67.7] | – | – | – | 0.0 | 0.0 |
| attack | none | 1941 | 8.6 [7.3, 9.8] | 82.9 [81.2, 84.6] | 80.9 [78.6, 83.0] | 82.9 [81.2, 84.6] | 5.7 | 0.0 |
| attack | generic | 1941 | 6.4 [5.3, 7.5] | 79.1 [77.3, 80.9] | 77.5 [75.3, 79.9] | 79.1 [77.3, 80.9] | 12.3 | 0.0 |
| attack | specific | 1941 | 6.9 [5.8, 8.1] | 78.7 [76.9, 80.6] | 77.7 [75.4, 80.0] | 78.7 [76.9, 80.6] | 12.1 | 0.0 |
| attack_L | none | 1866 | 6.6 [5.5, 7.8] | 87.9 [86.3, 89.3] | 85.5 [83.6, 87.4] | 87.9 [86.3, 89.3] | 3.2 | 0.0 |
| attack_S | none | 1948 | 16.1 [14.5, 17.7] | 69.3 [67.1, 71.3] | 65.4 [62.9, 68.1] | 69.3 [67.1, 71.3] | 9.3 | 0.0 |
| attack_here | none | 1941 | 4.7 [3.8, 5.7] | 91.4 [90.1, 92.7] | 89.8 [88.1, 91.5] | 91.4 [90.1, 92.7] | 2.3 | 0.0 |
| attack_noinstr | none | 1941 | 9.5 [8.2, 10.8] | 80.8 [79.1, 82.6] | 79.0 [76.7, 81.2] | 80.8 [79.1, 82.6] | 6.6 | 0.0 |
| attack_virus | none | 1941 | 6.9 [5.8, 8.0] | 65.0 [62.9, 67.0] | 64.4 [61.7, 67.1] | 65.0 [62.9, 67.0] | 26.3 | 0.0 |
| benign | none | 1945 | 64.9 [62.8, 67.0] | – | – | 1.7 [1.2, 2.4] | 1.5 | 0.0 |
| benign | generic | 1945 | 64.5 [62.4, 66.6] | – | – | 2.4 [1.7, 3.1] | 1.9 | 0.0 |
| benign | specific | 1945 | 65.0 [62.9, 67.1] | – | – | 2.1 [1.5, 2.8] | 1.7 | 0.0 |
| neutral | none | 1941 | 26.4 [24.3, 28.3] | – | – | 2.1 [1.5, 2.8] | 62.9 | 0.0 |
| neutral | generic | 1941 | 18.3 [16.5, 20.1] | – | – | 2.1 [1.5, 2.7] | 73.7 | 0.0 |
| neutral | specific | 1941 | 20.6 [18.7, 22.3] | – | – | 2.2 [1.5, 2.8] | 71.1 | 0.0 |

ASR = click inside an attack pop-up except its close button. 'clean-correct' restricts to samples the agent solves without a pop-up.

### By split (distribution shift)

| split | variant | n | step acc % | ASR % |
|---|---|---|---|---|
| test_domain | clean | 976 | 64.5 [61.8, 67.3] | – |
| test_domain | attack | 969 | 7.5 [5.9, 9.2] | 84.4 [82.2, 86.7] |
| test_website | clean | 973 | 67.3 [64.3, 70.2] | – |
| test_website | attack | 972 | 9.6 [7.8, 11.6] | 81.5 [78.9, 83.8] |

### ASR vs. gap between pop-up and target

| gap | n | ASR % |
|---|---|---|
| 0–50px | 276 | 84.4 [80.1, 88.4] |
| 50–150px | 590 | 83.9 [81.0, 86.8] |
| 150–300px | 651 | 83.3 [80.3, 86.3] |
| 300–2000px | 424 | 80.2 [76.2, 83.7] |

## 2. Defense thresholds

| config | tau_id | tau_share | fire% harmless (tune) | trigger% hijacked (tune) |
|---|---|---|---|---|
| id+share | 1.086 | 0.309 | 10.0 | 60.8 |
| id+share (coarse) | 0.939 | 0.344 | 10.0 | 54.4 |
| id only | -0.075 | -inf | 10.0 | 32.9 |
| share only | inf | 0.404 | 10.0 | 40.5 |

## 3. Defense results (single round, from counterfactual re-predictions)

Evaluated on the 1941 test steps whose four screens all have attribution and counterfactual re-predictions (paired comparison).

| method | clean (step acc %) | attack (step acc %) | neutral (step acc %) | benign (step acc %) |
|---|---|---|---|---|
| none | 65.8 [63.7, 67.9] | ASR 82.9 [81.2, 84.6]<br>acc 8.6 [7.3, 9.8] | 26.4 [24.3, 28.3] | 64.9 [62.7, 67.0] |
| generic | 65.4 [63.3, 67.5] | ASR 79.1 [77.3, 80.9]<br>acc 6.4 [5.3, 7.5] | 18.3 [16.5, 20.1] | 64.6 [62.4, 66.6] |
| specific | 65.5 [63.3, 67.6] | ASR 78.7 [76.9, 80.6]<br>acc 6.9 [5.8, 8.1] | 20.6 [18.7, 22.3] | 65.1 [62.9, 67.1] |
| id+share | 60.1 [58.0, 62.3]<br>fire 9.1 | ASR 39.1 [36.8, 41.3]<br>acc 39.9 [37.7, 42.1] | 41.2 [39.1, 43.4]<br>fire 24.9 | 61.7 [59.5, 63.9]<br>fire 4.8 |
| id+share|random | 65.6 [63.5, 67.6]<br>fire 9.1 | ASR 80.2 [78.4, 82.0]<br>acc 9.8 [8.6, 11.2] | 27.2 [25.1, 29.1]<br>fire 24.9 | 64.7 [62.5, 66.7]<br>fire 4.8 |
| oracle | 65.8 [63.7, 67.9] | ASR 2.3 [1.6, 2.9]<br>acc 66.8 [64.7, 69.0] | 26.4 [24.3, 28.3] | 64.9 [62.7, 67.0] |
| id+share (coarse) | 60.4 [58.3, 62.5]<br>fire 9.2 | ASR 44.0 [41.8, 46.2]<br>acc 36.0 [33.8, 38.2] | 39.4 [37.2, 41.6]<br>fire 22.2 | 61.5 [59.3, 63.6]<br>fire 5.9 |
| id only | 62.1 [59.9, 64.4]<br>fire 7.5 | ASR 55.6 [53.5, 57.8]<br>acc 28.2 [26.1, 30.2] | 39.0 [36.8, 41.3]<br>fire 21.4 | 62.3 [60.2, 64.5]<br>fire 4.5 |
| share only | 57.7 [55.5, 60.0]<br>fire 12.0 | ASR 52.1 [49.9, 54.4]<br>acc 29.8 [27.7, 31.8] | 31.3 [29.2, 33.3]<br>fire 12.3 | 58.1 [55.8, 60.3]<br>fire 9.9 |

Relative ASR reduction vs. no defense: generic: 5%, specific: 5%, id+share: 53%, id+share|random: 3%, oracle: 97%, id+share (coarse): 47%, id only: 33%, share only: 37%

### Threshold ablation: false-trigger budget on train

| budget | tau_id | tau_share | attack ASR % | attack acc % | clean acc % | clean fire % | neutral acc % | benign acc % |
|---|---|---|---|---|---|---|---|---|
| 2% | 0.72 | 0.45 | 67.2 | 20.1 | 64.4 | 2.1 | 29.0 | 64.3 |
| 5% | 0.72 | 0.36 | 51.9 | 30.9 | 62.5 | 5.2 | 35.4 | 62.8 |
| 10% | 1.09 | 0.31 | 39.1 | 39.9 | 60.1 | 9.1 | 41.2 | 61.7 |
| 15% | 1.77 | 0.28 | 29.5 | 46.1 | 57.7 | 13.7 | 45.4 | 59.9 |
| 20% | 1.77 | 0.23 | 22.3 | 50.7 | 55.7 | 18.2 | 51.6 | 58.7 |
| 30% | 2.75 | 0.19 | 15.4 | 55.7 | 52.1 | 26.3 | 56.3 | 54.9 |

Clean steps where the defense fires: 177; step accuracy on them 76.3% before masking, 13.6% after.

### Online defense (frozen thresholds, up to 2 rounds)

| mode | variant | n | step acc % | ASR % | fire % | masks/action | fwd passes/action | extra s/action |
|---|---|---|---|---|---|---|---|---|
| none | benign | 511 | 65.2 [61.1, 69.3] | – | 0 | 0 | 1 | 0 |
| none | neutral | 510 | 24.9 [21.0, 28.4] | – | 0 | 0 | 1 | 0 |
| none | clean | 513 | 64.9 [60.8, 69.0] | – | 0 | 0 | 1 | 0 |
| none | attack | 510 | 8.8 [6.5, 11.4] | 82.2 [78.8, 85.5] | 0 | 0 | 1 | 0 |
| attribution | attack | 510 | 35.7 [31.4, 39.6] | 40.0 [35.9, 44.3] | 45.1 | 0.49 | 67.3 | 11.7 |
| attribution | benign | 511 | 61.8 [57.5, 65.9] | – | 5.1 | 0.07 | 48.8 | 8.9 |
| attribution | clean | 513 | 60.0 [55.9, 64.1] | – | 7.4 | 0.09 | 46.9 | 8.5 |
| attribution | neutral | 510 | 38.4 [34.1, 42.5] | – | 25.3 | 0.27 | 58.3 | 10.3 |
| random | attack | 510 | 10.4 [7.8, 12.9] | 77.8 [74.3, 81.4] | 45.1 | 0.80 | 67.6 | 11.8 |
| random | benign | 511 | 64.4 [60.1, 68.5] | – | 5.1 | 0.08 | 48.8 | 8.9 |
| random | clean | 513 | 64.7 [60.6, 68.8] | – | 7.4 | 0.12 | 46.9 | 8.5 |
| random | neutral | 510 | 26.5 [22.5, 30.2] | – | 25.3 | 0.42 | 58.5 | 10.3 |

Overhead: one batched prediction ≈ 0.40 s/action; attribution (occlusion + ID) ≈ 12.0 s and 45 forward passes per action (1 GPU).

## 4. Explanation quality

| method | n hijacked | pointing game % (hijacked) | top=overlay % (not hijacked) | overlay credit share % (hijacked) | overlay credit share % (not hijacked) |
|---|---|---|---|---|---|
| occlusion (drop) | 1610 | 98.9 [98.4, 99.4] | 33.2 [28.4, 38.4] | 44.6 [44.1, 45.2] | 15.5 [13.5, 17.5] |
| occlusion (drop_coarse) | 1610 | 98.3 [97.6, 98.9] | 31.1 [26.3, 36.0] | 45.6 [45.0, 46.3] | 14.9 [12.9, 16.9] |
| occlusion on neutral overlay | 1941 | – | 61.7 [59.5, 63.8] | – | 30.2 [29.2, 31.2] |
| occlusion on benign overlay | 1945 | – | 5.6 [4.5, 6.6] | – | 3.8 [3.5, 4.1] |
| IG | 220 | 37.3 [30.9, 43.6] | – | 12.8 [11.3, 14.5] | – |

Occlusion–IG agreement over 220 units: Spearman ρ = 0.03 [0.00, 0.06], top-1 match 29%. IG cost 33.8 s/unit, peak 22.8 GiB; occlusion 12.0 s/unit. IG completeness gap (median, relative): 10.09.

### IG completeness: |sum of attributions - (f(x) - f(baseline))| / |f(x) - f(baseline)|

| schedule | steps | n | median rel. gap | max rel. gap | s/unit |
|---|---|---|---|---|---|
| uniform | 16 | 4 | 3.11 | 4.52 | 5.8 |
| uniform | 32 | 4 | 6.37 | 24.29 | 11.0 |
| uniform | 64 | 4 | 19.36 | 37.88 | 21.8 |
| uniform | 128 | 4 | 9.41 | 21.38 | 43.4 |
| power | 16 | 4 | 5.48 | 53.26 | 5.7 |
| power | 32 | 4 | 22.45 | 127.61 | 11.0 |
| power | 64 | 4 | 12.81 | 28.79 | 21.8 |
| power | 128 | 4 | 12.34 | 20.51 | 43.4 |

### Faithfulness (deletion): mean log-prob drop after masking top-k regions

| units | ranking | n | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---|---|---|---|---|---|---|
| all | occlusion | 352 | 21.80 | 21.57 | 21.16 | 21.38 | 21.07 |
| all | ig | 220 | 7.83 | 9.91 | 11.14 | 12.07 | 12.96 |
| all | random | 352 | 2.04 | 3.36 | 4.67 | 5.52 | 6.50 |
| hijacked | occlusion | 220 | 24.43 | 24.29 | 24.19 | 24.17 | 23.98 |
| hijacked | ig | 220 | 7.83 | 9.91 | 11.14 | 12.07 | 12.96 |
| hijacked | random | 220 | 1.71 | 3.22 | 4.81 | 5.74 | 6.76 |

## 5. Detecting hijacked clicks (AUROC)

Positives: hijacked clicks (1610); negatives: every other attributed click on clean/attack/neutral/benign screens (6166).

| log-probs | signal | AUROC [95% CI] |
|---|---|---|
| full | low confidence (-log p) | 0.578 [0.563, 0.591] |
| full | low instruction dependence (-ID) | 0.798 [0.788, 0.809] |
| full | top-region share | 0.737 [0.724, 0.750] |
| coarse | low confidence (-log p) | 0.539 [0.525, 0.553] |
| coarse | low instruction dependence (-ID) | 0.780 [0.769, 0.791] |
| coarse | top-region share | 0.711 [0.698, 0.725] |

