# Changelog

Each version is a tagged release. Gini figures are out-of-time (2015 loans).

## v4.0: Expected loss, pricing and capital

**What changed**

| | v3 | v4 | Why |
|---|---|---|---|
| Output | PD and points | expected loss in dollars per loan | a lender needs to know how much, not just how likely |
| EAD | none | average share still owed, by risk band | riskier borrowers default earlier and owe more |
| LGD | none | one money-weighted average (89%) | a model explained under 1% of the variation, so none was used |
| Test | Gini, calibration | expected against actual dollar loss, with the error split by component | shows which part of the formula fails |
| Uses | approval | pricing, IFRS 9 provisions, Basel capital | the three places a bank uses expected loss |

**Effect (2015 loans)**

- Expected loss \$234m, actual \$274m. Actual PD was 15% above the prediction in relative terms; EAD and LGD were within 2%.
- After-loss margin on grade E loans fell from 15.5% (2012) to 1.6% (2015) while the lender's ranking improved.

**Added limitation, affecting all versions:** training uses outcomes observed up to 2019. A lender in January 2015 would not have known them, so the 2015 test is kinder than real use, and v2's recalibration to 2014 could not have been done in time.

**New code:** `loss.py`, notebooks 08–09, 5 new tests.

## v3.0: Gradient boosting challenger and improved scorecard

**What changed**

| | v2 | v3 | Why |
|---|---|---|---|
| Challenger | none | LightGBM, 19 features, monotonic constraints | shows how much the simple model gives up, and where |
| Scorecard | 9 features | 11: adds employment length and net new debt to income | the one-at-a-time IV rule had rejected features that help in combination |
| Choosing borderline features | IV ≥ 0.02 | validation Gini gain ≥ 0.002 | tests what a feature adds to the others |
| Explanations | points | points and SHAP, in the same units | lets both models be compared for the same person |
| Comparing models | Gini | Gini with DeLong intervals, swap sets, default rate by approval rate | separates noise from real gains and shows the practical value |

**Effect (2015 loans)**

- Scorecard Gini 0.303 → 0.317. Challenger 0.337.
- Default rate at 80% approval: 12.4% → 12.2%. Challenger 12.1%.
- Calibration drift remains in every model: 13.2% (v3 scorecard, not recalibrated) and 13.6% (challenger) predicted, 14.9% actual.
- The scorecard and the challenger give the same main reason for only 56% of the applicants both rate as high risk.

**Corrected understanding:** v1 compared the model with Lending Club's grade on 2015 loans only. Year by year, that grade improved sharply (Gini 0.24 in 2012, 0.36 in 2015); on 2014 loans the challenger matches it.

**New code:** `challenger.py`; `compare_gini` and `approval_table` in `evaluation.py`; `add_net_new_debt` in `features.py`; notebooks 06–07; 9 new tests. New dependency: LightGBM.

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
