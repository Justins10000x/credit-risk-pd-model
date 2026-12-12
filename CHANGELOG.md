# Changelog

Each version is a tagged release. Gini figures are out-of-time (2015 loans).

## v2.0: Weight of Evidence scorecard

**What changed**

| | v1 | v2 | Why |
|---|---|---|---|
| Feature treatment | raw values, scaled | WoE bins (monotonic, ≥5% of loans each, ≤8 bins) | handles curved effects, missing values and outliers; every bin gets readable points |
| Missing values | median + missing flag | own bin with its own risk | missing employment length turned out to be a strong risk signal |
| Features | all 19 | 9 with IV ≥ 0.02 and WoE correlation < 0.6 | fewer, defensible variables, as a scorecard team would choose |
| Output | PD | PD plus points (600 = 50:1 odds, PDO 20) | the format lenders run and explain to customers |
| Calibration | as trained | intercept recalibrated to the latest known year (2014) | standard fix for level drift |
| Monitoring | none | score PSI and per-feature PSI | the check banks run monthly without waiting for outcomes |

**Effect**

- Gini 0.322 → 0.303: the cost of dropping weak features and forcing monotonic effects.
- 2015 mean PD 13.4% (recalibrated) against 14.9% actual: recalibrating to the past barely helped.
- Score PSI 0.0003: applicants didn't change, but default rates at every score rose 6–18%. Outcome-based back-testing catches this kind of drift; PSI can't.

**New code:** `woe.py`, `scorecard.py`, `stability.py`, `plotting.py`, notebooks 04–05, 7 new tests.

**Fixed:** notebook 01 loaded three columns for all 2.2m loans at once and ran out of memory on a 3 GB machine; it now reads in chunks (peak memory 3.7 GB → 0.2 GB).

## v1.0: Baseline PD model

- Default definition (charge-off), sample restricted to 36-month loans issued 2007–2015 so every outcome is known.
- Leakage guard: post-issue columns blocked in code; a leaky model scores AUC 1.000 as a demonstration.
- Logistic regression on 19 application features; train 2007–14, out-of-time test 2015.
- Gini 0.322 against Lending Club's own `sub_grade` at 0.357.
- Found that 2015 PDs were under-predicted by 9–18% in 9 of 10 deciles.
