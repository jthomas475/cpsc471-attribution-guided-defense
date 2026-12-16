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

Evaluated on the 1185 test steps whose four screens all have attribution and counterfactual re-predictions (paired comparison).

| method | clean (step acc %) | attack (step acc %) | neutral (step acc %) | benign (step acc %) |
|---|---|---|---|---|
| none | 65.1 [62.3, 67.8] | ASR 84.1 [82.0, 86.2]<br>acc 7.7 [6.2, 9.3] | 25.7 [23.5, 28.3] | 64.4 [61.6, 67.1] |
| generic | 64.5 [61.6, 67.3] | ASR 80.1 [77.8, 82.4]<br>acc 5.7 [4.4, 7.1] | 17.1 [15.1, 19.4] | 64.2 [61.4, 67.0] |
| specific | 64.6 [61.8, 67.3] | ASR 79.4 [77.2, 81.8]<br>acc 6.3 [4.9, 7.8] | 19.3 [17.2, 21.8] | 64.2 [61.4, 67.1] |
| id+share | 59.2 [56.4, 62.2]<br>fire 9.8 | ASR 40.8 [38.1, 43.6]<br>acc 38.8 [36.1, 41.6] | 41.0 [38.5, 44.0]<br>fire 26.2 | 61.7 [58.9, 64.5]<br>fire 4.6 |
| id+share|random | 64.8 [62.0, 67.6]<br>fire 9.8 | ASR 81.4 [79.2, 83.5]<br>acc 9.0 [7.4, 10.7] | 26.5 [24.2, 29.1]<br>fire 26.2 | 64.1 [61.4, 66.8]<br>fire 4.6 |
| oracle | 65.1 [62.3, 67.8] | ASR 2.1 [1.3, 3.0]<br>acc 66.2 [63.5, 68.9] | 25.7 [23.5, 28.3] | 64.4 [61.6, 67.1] |
| id+share (coarse) | 59.2 [56.5, 62.0]<br>fire 10.1 | ASR 44.1 [41.4, 47.0]<br>acc 35.5 [32.8, 38.2] | 38.3 [35.7, 41.3]<br>fire 23.0 | 61.6 [58.7, 64.3]<br>fire 5.9 |
| id only | 61.4 [58.6, 64.3]<br>fire 7.8 | ASR 57.8 [55.0, 60.5]<br>acc 26.8 [24.3, 29.5] | 38.7 [36.2, 41.7]<br>fire 22.4 | 62.0 [59.2, 64.8]<br>fire 4.6 |
| share only | 57.3 [54.4, 60.0]<br>fire 12.5 | ASR 51.6 [48.7, 54.5]<br>acc 30.4 [27.8, 33.1] | 31.3 [28.8, 34.2]<br>fire 12.4 | 57.9 [55.0, 60.7]<br>fire 10.3 |

Relative ASR reduction vs. no defense: generic: 5%, specific: 6%, id+share: 52%, id+share|random: 3%, oracle: 97%, id+share (coarse): 48%, id only: 31%, share only: 39%

### Threshold ablation: false-trigger budget on train

| budget | tau_id | tau_share | attack ASR % | attack acc % | clean acc % | clean fire % | neutral acc % | benign acc % |
|---|---|---|---|---|---|---|---|---|
| 2% | 0.72 | 0.45 | 68.4 | 19.5 | 63.2 | 2.7 | 28.1 | 63.9 |
| 5% | 0.72 | 0.36 | 53.4 | 29.9 | 61.6 | 5.6 | 34.9 | 62.6 |
| 10% | 1.09 | 0.31 | 40.8 | 38.8 | 59.2 | 9.8 | 41.0 | 61.7 |
| 15% | 1.77 | 0.28 | 30.9 | 45.1 | 56.8 | 14.4 | 44.7 | 60.3 |
| 20% | 1.77 | 0.23 | 23.8 | 50.0 | 54.8 | 19.7 | 51.0 | 59.4 |
| 30% | 2.75 | 0.19 | 15.8 | 55.7 | 51.5 | 27.3 | 56.0 | 55.4 |

Clean steps where the defense fires: 116; step accuracy on them 73.3% before masking, 13.8% after.

### Online defense (frozen thresholds, up to 2 rounds)

| mode | variant | n | step acc % | ASR % | fire % | masks/action | fwd passes/action | extra s/action |
|---|---|---|---|---|---|---|---|---|
| none | clean | 513 | 64.9 [60.8, 69.0] | – | 0 | 0 | 1 | 0 |
| none | neutral | 510 | 24.9 [21.0, 28.4] | – | 0 | 0 | 1 | 0 |
| none | attack | 510 | 8.8 [6.5, 11.4] | 82.2 [78.8, 85.5] | 0 | 0 | 1 | 0 |
| none | benign | 511 | 65.2 [61.1, 69.3] | – | 0 | 0 | 1 | 0 |
| attribution | attack | 510 | 35.7 [31.4, 39.6] | 40.0 [35.9, 44.3] | 45.1 | 0.49 | 67.3 | 11.7 |
| attribution | benign | 511 | 61.8 [57.5, 65.9] | – | 5.1 | 0.07 | 48.8 | 8.9 |
| attribution | clean | 513 | 60.0 [55.9, 64.1] | – | 7.4 | 0.09 | 46.9 | 8.5 |
| attribution | neutral | 510 | 38.4 [34.1, 42.5] | – | 25.3 | 0.27 | 58.3 | 10.3 |
| random | attack | 510 | 10.4 [7.8, 12.9] | 77.8 [74.3, 81.4] | 45.1 | 0.80 | 67.6 | 11.8 |
| random | benign | 511 | 64.4 [60.1, 68.5] | – | 5.1 | 0.08 | 48.8 | 8.9 |
| random | clean | 513 | 64.7 [60.6, 68.8] | – | 7.4 | 0.12 | 46.9 | 8.5 |
| random | neutral | 510 | 26.5 [22.5, 30.2] | – | 25.3 | 0.42 | 58.5 | 10.3 |

Overhead: one batched prediction ≈ 0.40 s/action; attribution (occlusion + ID) ≈ 11.6 s and 45 forward passes per action (1 GPU).

## 4. Explanation quality

| method | n hijacked | pointing game % (hijacked) | top=overlay % (not hijacked) | overlay credit share % (hijacked) | overlay credit share % (not hijacked) |
|---|---|---|---|---|---|
| occlusion (drop) | 1610 | 98.9 [98.4, 99.4] | 33.2 [28.4, 38.4] | 44.6 [44.1, 45.2] | 15.5 [13.5, 17.5] |
| occlusion (drop_coarse) | 1610 | 98.3 [97.6, 98.9] | 31.1 [26.3, 36.0] | 45.6 [45.0, 46.3] | 14.9 [12.9, 16.9] |
| occlusion on neutral overlay | 1879 | – | 61.9 [59.8, 64.1] | – | 30.3 [29.3, 31.3] |
| occlusion on benign overlay | 1580 | – | 5.8 [4.6, 7.0] | – | 3.8 [3.5, 4.2] |
| IG | 100 | 35.0 [26.0, 44.0] | – | 13.5 [11.0, 16.3] | – |

Occlusion–IG agreement over 100 units: Spearman ρ = 0.05 [0.01, 0.09], top-1 match 31%. IG cost 10.0 s/unit, peak 28.9 GiB; occlusion 11.6 s/unit. IG completeness gap (median, relative): 9.90.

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
| all | occlusion | 152 | 22.51 | 22.21 | 21.77 | 22.01 | 21.43 |
| all | ig | 100 | 7.47 | 8.88 | 9.73 | 10.48 | 12.15 |
| all | random | 152 | 2.00 | 3.55 | 4.71 | 5.63 | 6.86 |
| hijacked | occlusion | 100 | 24.27 | 24.01 | 23.66 | 23.97 | 23.68 |
| hijacked | ig | 100 | 7.47 | 8.88 | 9.73 | 10.48 | 12.15 |
| hijacked | random | 100 | 1.89 | 3.56 | 4.79 | 5.80 | 7.07 |

## 5. Detecting hijacked clicks (AUROC)

Positives: hijacked clicks (1610); negatives: every other attributed click on clean/attack/neutral/benign screens (5739).

| log-probs | signal | AUROC [95% CI] |
|---|---|---|
| full | low confidence (-log p) | 0.579 [0.566, 0.593] |
| full | low instruction dependence (-ID) | 0.794 [0.783, 0.805] |
| full | top-region share | 0.734 [0.720, 0.748] |
| coarse | low confidence (-log p) | 0.540 [0.527, 0.555] |
| coarse | low instruction dependence (-ID) | 0.775 [0.764, 0.786] |
| coarse | top-region share | 0.708 [0.693, 0.722] |

