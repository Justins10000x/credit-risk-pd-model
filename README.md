# Credit Risk: From Probability of Default to Expected Loss

**Question:** using only what a lender knows when someone applies, how likely is a personal loan to default, and how far can a transparent model get compared with the lender's own risk grade, and how much money would the lender lose?

Built on 618,584 Lending Club personal loans (US, 2007–2015), following the practices a UK bank's credit risk team would expect: a clear default definition, leakage controls, out-of-time testing, calibration checks, a champion benchmark, a points-based scorecard, stability monitoring, a machine learning challenger, and expected loss in dollars.

> **Status:** v4, complete. The [changelog](CHANGELOG.md) explains what changed in each version and why.

**In one minute**

- An **11-feature scorecard** ranks unseen 2015 loans with a Gini of 0.317, within 0.02 of a gradient boosting model (0.337), and can be read as a points table.
- With exposure and recovery rates added, it predicted **\$234m** of losses on \$3.6bn of 2015 lending. Actual losses were **\$274m**.
- Nearly all of that gap came from the **level of PD**. Ranking, exposure and recovery all held up. No version of the model, simple or complex, foresaw that similar borrowers would default more often in 2015.

---

## Results

### v4: expected loss, pricing and capital

Expected loss = PD × EAD × LGD, using the v3 scorecard for PD.

| 2015 loans (\$3.62bn lent) | Used in the model | Actual | Actual / used |
|---|---|---|---|
| PD, weighted by loan size | 12.6% | 14.5% | 1.15 |
| EAD: share of the loan still owed at default | 57.6% | 58.5% | 1.02 |
| LGD: share of that never recovered | 89.1% | 89.3% | 1.00 |
| **Total loss** | **\$234m** | **\$274m** | **1.17** |

**Key findings**

- **Averages beat models for EAD and LGD.** Gradient boosting explained about 2% of the variation in EAD and under 1% in LGD on 2015 loans, because both depend on what happens after the loan is made. LGD is therefore a single average, and EAD an average per risk band.
- **The miss was not bad luck.** If loans defaulted independently, the total would typically vary by about \$2m. It missed by \$40m. Loans share an economy and a lender, which is why capital formulas include correlation.
- **Better ranking didn't protect the lender's margin.** From 2012 to 2015 Lending Club's grade ranked borrowers better each year, but rates fell while losses rose. What was left after losses on grade E loans fell from 15.5% of lending to 1.6%.
- **The scorecard adds information to the lender's own grade.** Within every grade from A to E, the half it rated riskier paid a similar rate but lost more.
- **Provisions and capital:** moving a new loan from IFRS 9 Stage 1 (12-month loss) to Stage 2 (lifetime loss) multiplies its provision by about 3.3. The Basel IRB formula gives capital of 9.1% of lending, against 6% under the standardised approach, because LGD on unsecured loans is so high.

![Expected and actual loss](reports/figures/08_expected_vs_actual_loss.png)

![Pricing and capital](reports/figures/09_pricing_and_capital.png)

### v3: challenger model, and what the scorecard learned from it

| Tested on 283,026 loans from 2015 | Features | Gini | Default rate if the safest 80% are approved |
|---|---|---|---|
| v2 scorecard | 9 | 0.303 | 12.4% |
| v1 logistic regression | 19 | 0.322 | 12.2% |
| **v3 scorecard (recommended)** | **11** | **0.317** | **12.2%** |
| Challenger: gradient boosting with direction constraints | 19 | 0.337 | 12.1% |
| Challenger without constraints | 19 | 0.346 | 11.9% |
| Lending Club's own `sub_grade` | n/a | 0.357 | 11.9% |

**Key findings**

- **The challenger showed what the scorecard was missing.** Its advantage comes partly from interactions, above all between existing card debt, loan size and loan purpose. For people borrowing to pay off debt, default is lowest (11.2%) when the loan roughly equals their card debt and reaches 16.6% when it is 3–5 times larger. Other loans show no such dip.
- **One readable feature captures much of that.** Adding *net new debt to income* and employment length to the scorecard closes about 40% of the challenger's lead on 2015 loans, and the result is still a points table. The gain is smaller on validation loans (0.006 Gini against 0.014 on 2015), so the size is uncertain.
- **Explanations depend on the model, not just the borrower.** Among applicants both models rate in their riskiest 20%, the scorecard and the challenger agree on the main reason only **56%** of the time. Refitted on resampled data, each agrees with itself about 86–87% of the time.
- **More complexity did not fix calibration.** The challenger predicts 13.6% defaults for 2015 against 14.9% actual: the same drift as the simpler models.
- **The benchmark itself moved.** Lending Club's grade improved from a Gini of 0.24 on 2012 loans to 0.36 on 2015 loans. Tested out-of-time on 2014 loans, the challenger and their grade are level (0.318 and 0.319).

**Recommendation:** v3 scorecard as champion, with the challenger run alongside it. The remaining gap is about 15 defaults per 10,000 approved loans at 80% approval, weighed against PDs that move twice as much when the model is refitted (±8.5% against ±4.2% of a person's PD) and a model that can't be read directly.

![What the challenger spotted, and how often explanations agree](reports/figures/07_explanations_and_new_feature.png)

![Challenger against champion](reports/figures/06_challenger_vs_champion.png)

### v2: points-based scorecard

A Weight of Evidence (WoE) scorecard with 9 features: 600 points = 50:1 odds of repaying, and every 20 points doubles the odds.

| Out-of-time (2015 loans) | v1 logistic regression | v2 scorecard | Lending Club `sub_grade` |
|---|---|---|---|
| Features | 19 raw | 9 WoE-binned | (their internal model) |
| Gini | 0.322 | 0.303 | 0.357 |
| Mean predicted PD vs actual 14.9% | 13.4% | 13.4% (after recalibration) | n/a |

**Key findings**

- **Explainability cost about 0.02 of Gini.** Dropping 10 weak features (IV < 0.02) and forcing every effect to be monotonic took Gini from 0.322 to 0.303. In return, every applicant's score is a sum of 9 readable points values. Keeping all features would recover about half of that loss (Gini 0.313).
- **The population didn't shift, but its risk did.** The score's Population Stability Index between 2007–14 and 2015 is **0.0003** (completely stable), yet 2015 loans defaulted **6–18% more often than earlier loans with the same score**. PSI only watches who applies, so this kind of drift shows up only in outcome-based back-testing.
- **Recalibration can't fix what the past didn't show.** Recalibrating to the latest known year (2014, 13.7% default rate) moved the 2015 prediction from 13.1% to 13.4%, against an actual 14.9%. An illustrative uplift of about **11.5%** would have been needed, which is the role a margin of conservatism plays in PRA-regulated PD models.
- **Missing values carry information, and sometimes artefacts.** WoE binning showed that a missing employment length signals high risk (19% default rate against 12–14%). It also showed that "missing" mortgage-account counts just mean "issued before 2012", a data-collection artefact that appears as a false 1.2 PSI.

![Score drift and calibration](reports/figures/05_score_drift_and_calibration.png)

![Information Value and FICO WoE](reports/figures/04_iv_and_fico_woe.png)

Extract of the scorecard (full table in `reports/v2_points_table.csv`):

| FICO band | Share of loans | Default rate | Points |
|---|---|---|---|
| below 677 | 25% | 17.7% | 51 |
| 677–692 | 23% | 15.2% | 56 |
| 692–702 | 13% | 13.2% | 60 |
| 702–712 | 10% | 11.4% | 64 |
| 712–722 | 8% | 9.9% | 68 |
| 722–742 | 10% | 8.5% | 72 |
| 742–762 | 5% | 6.8% | 78 |
| 762+ | 6% | 4.6% | 88 |

### v1: baseline logistic regression

| | Train | Validation (in-time) | Out-of-time (2015) |
|---|---|---|---|
| Loans | 268,446 | 67,112 | 283,026 |
| Observed default rate | 13.1% | 13.1% | 14.9% |
| Mean predicted PD | 13.1% | 13.1% | 13.4% |
| AUC | 0.659 | 0.661 | 0.661 |
| Gini | 0.318 | 0.321 | 0.322 |
| KS | 0.229 | 0.234 | 0.233 |

- **Stable ranking, no overfitting:** Gini is the same on training, in-time and out-of-time data.
- **Close to the lender's own grade:** Lending Club's `sub_grade` reaches a Gini of 0.357 on 2015 loans; v1 reaches 0.322 from public application data only (about 90%). v3 shows how that benchmark changed over time.
- **Leakage check:** a model using post-issue columns (principal repaid, recoveries, latest FICO) scores an out-of-time AUC of 1.000, which is why those columns are blocked in code.
- **Gini is modest because the population is pre-screened:** only approved loans (FICO 660+) are observed, which narrows the spread of risk.

![ROC and calibration](reports/figures/03_roc_and_calibration.png)

---

## Data

- **Source:** Lending Club accepted loans 2007–2018 ([Kaggle: wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club), file `accepted_2007_to_2018Q4.csv.gz`). Not included in this repo.
- **Sample:** 36-month loans issued 2007–2015 with a final outcome. Later loans are excluded because most hadn't finished by the end of the data (right-censoring); see notebook 01.
- **Default definition:** `Charged Off` or `Default` = 1, `Fully Paid` = 0. Loans still running, and loans issued under Lending Club's older credit policy, are excluded.

## Method

1. **Default definition and sample** ([01](notebooks/01_data_and_default_definition.ipynb)): define the target and keep only loans whose outcome is known.
2. **Leakage control and features** ([02](notebooks/02_leakage_and_features.ipynb)): remove every column only known after the loan was issued. Lending Club's own grade and interest rate are kept out of the features and used as a benchmark instead.
3. **Baseline model** ([03](notebooks/03_baseline_pd_model.ipynb)): logistic regression in a scikit-learn pipeline (median imputation with missing flags, scaling, one-hot encoding).
4. **WoE binning and Information Value** ([04](notebooks/04_woe_binning.ipynb)): 20 quantile bins per feature, merged until the default rate is monotonic, every bin holds at least 5% of loans, and there are at most 8 bins. Missing values get their own bin. Features are kept if IV ≥ 0.02 and their WoE correlation with a stronger feature is below 0.6.
5. **Scorecard** ([05](notebooks/05_scorecard.ipynb)): logistic regression on WoE values, with a check that every coefficient has the expected sign, scaled to points (600 = 50:1 odds, 20 points to double the odds). Then intercept recalibration to the most recent known year, score and feature PSI, and default rates by score band compared across periods.
6. **Challenger** ([06](notebooks/06_challenger_model.ipynb)): LightGBM gradient boosting on the same 19 features. Settings chosen by training on 2007–13 and checking on 2014. Monotonic constraints stop the PD moving the wrong way for 13 features. Compared using paired DeLong tests, a swap-set analysis and default rates at fixed approval rates.
7. **Explanation and improved scorecard** ([07](notebooks/07_explaining_the_challenger.ipynb)): TreeSHAP contributions next to the scorecard's own; reasons for decline tested across 10 refits on resampled data; interactions located by removing them one feature at a time; features added to the scorecard only if they improve validation Gini by at least 0.002.
8. **EAD, LGD and expected loss** ([08](notebooks/08_expected_loss.ipynb)): measured on defaulted loans, weighted by money; recoveries checked for incomplete collection; predicted against actual dollar losses on 2015 loans, with the error split by component.
9. **Pricing, provisions and capital** ([09](notebooks/09_pricing_provisions_capital.ipynb)): interest received against losses by grade and year; 12-month and lifetime expected loss; Basel IRB "other retail" formula, checked against the framework's published example risk weights.
10. **Validation throughout:** train on 2007–2014, check overfitting on an in-time holdout, test on 2015 loans the model never saw. Discrimination (AUC, Gini, KS) and calibration (predicted vs observed by decile, Brier score) are reported separately.

## Limitations

- **Lifetime, not 12-month, PD.** The label is "defaulted at any point in a 3-year loan". Basel IRB PDs use a 12-month horizon, so these numbers aren't directly comparable to regulatory PDs.
- **Charge-off is a later event than regulatory default.** Basel/PRA default is 90+ days past due or unlikeliness to pay; charge-off happens later, so some regulatory defaults that later cured are labelled good.
- **Accepted loans only (reject inference).** We only see loans Lending Club approved. The model has never seen the riskiest applicants, so it may underestimate their risk if used on a wider population.
- **One lender, one country, one period.** US peer-to-peer lending in a fairly benign economy. Results won't transfer directly to a UK bank's book or to a recession.
- **No long-run calibration.** PDs are calibrated to 2007–2014 (and 2014 for the recalibration), not to a through-the-cycle average default rate as IRB requires, and the 2015 test shows the level can move by over 10% within a year. The margin-of-conservatism figure is an illustration from one year, not a calibrated MoC.
- **The cause of the 2015 drift is unknown.** Default rates rose at every score with no change in the features. Candidates include credit conditions during 2016–18 and changes in Lending Club's lending not captured by these fields; this data can't separate them.
- **Outcomes were known later than a real lender would know them.** The model trains on 2007–2014 loans using results up to early 2019. A lender building it in January 2015 would only have complete 36-month outcomes for loans made up to 2011. The out-of-time test is therefore kinder than real use, and the "recalibrate to 2014" step in v2 could not have been done in time for 2015 lending.
- **The 2015 test set has now been used in every version.** No setting was tuned on it, but the net new debt idea was first noticed while exploring 2015 results before being tested on validation loans. A further year of data would be a cleaner test of v3.
- **SHAP values describe the model, not cause and effect.** They say how the model reached a number, not what would change if the borrower acted differently, and they split shared effects between correlated features.
- **Confidence intervals cover sampling noise only.** The DeLong intervals don't include the chance that another year or a recession would change the ranking of the models.
- **EAD and LGD are simplified.** EAD is principal only, without unpaid interest. Recoveries are not discounted for the time they take, because the data has no recovery dates. LGD reflects fairly normal years, not the downturn LGD that capital rules require.
- **Provisions and capital are illustrations.** They use one 12-month share of defaults for all loans, no discounting and no economic scenarios. Real IFRS 9 and IRB models need all three, plus regulatory approval for IRB.
- **Pricing figures leave out costs.** "Left over" is interest minus losses, before funding and running costs.
- **Scorecard design choices cost accuracy.** The IV threshold, monotonic bins and minimum bin size trade about 0.02 of Gini for simplicity. Different choices are defensible; notebook 04 reports the sensitivity.
- **A time artefact in one feature.** `mort_acc` is missing for every loan before 2012, so its "Missing" bin reflects issue date, not borrower behaviour. It's never used when scoring 2015 or later loans, but it slightly affects the coefficient estimates.
- **Selection effects in features.** e.g. income verification was applied to riskier applicants, so "verified" correlates with higher default. Coefficients and points describe association, not cause.

## Roadmap

- [x] **v1** Default definition, leakage controls, baseline logistic regression, out-of-time validation
- [x] **v2** Weight of Evidence binning and Information Value, points-based scorecard, recalibration, population stability (PSI)
- [x] **v3** Gradient boosting challenger with SHAP explanations; accuracy vs explainability trade-off; improved scorecard
- [x] **v4** EAD and LGD from repayments and recoveries; expected loss against actual loss; pricing, provisions and capital

## How to run

```bash
conda env create -f environment.yml
conda activate creditrisk
# download accepted_2007_to_2018Q4.csv.gz from Kaggle into data/raw/
python scripts/make_dataset.py
pytest
jupyter lab   # run notebooks 01 → 09 in order (06 and 07 take several minutes each)
```

If you set this up before v3, run `conda env update -f environment.yml` to add LightGBM.

## Repo structure

```
├── CHANGELOG.md          # what changed in each version, and why
├── data/
│   ├── raw/              # Kaggle file goes here (not committed)
│   └── processed/        # cleaned Parquet built by make_dataset.py (not committed)
├── notebooks/            # the analysis, in order (01-03 v1, 04-05 v2, 06-07 v3, 08-09 v4)
├── reports/              # result tables (CSV) for each version
│   └── figures/          # charts used in this README
├── scripts/
│   └── make_dataset.py   # raw file → modelling dataset
├── src/creditrisk/       # reusable code imported by the notebooks
│   ├── config.py         # paths, sample definition, split years
│   ├── data.py           # loading, default definition, cleaning, splits
│   ├── features.py       # allowed features and forbidden (leakage) columns
│   ├── models.py         # v1 model pipeline
│   ├── woe.py            # WoE binning and Information Value
│   ├── scorecard.py      # feature selection, scorecard points, recalibration
│   ├── stability.py      # population and characteristic stability (PSI)
│   ├── challenger.py     # gradient boosting, SHAP contributions, reason codes
│   ├── loss.py           # EAD, LGD, expected loss, Basel retail capital formula
│   ├── evaluation.py     # AUC, Gini, KS, calibration, DeLong test, approval rates
│   └── plotting.py       # shared chart style
└── tests/                # default definition, parsing, metrics, leakage guard, WoE, scorecard, PSI, challenger, loss and capital
```
