# Structural Risk Pathways to Youth Isolation and Withdrawal in Korea

An analysis of the 2024 Korean Youth Life Survey (N = 15,098, ages 19-34) asking how structural disadvantage (unemployment, low income, low education, low household assets) accumulates and combines around social isolation, and whether entering isolation risk and sliding into severe withdrawal follow the same pattern.

**Authors:**  **Jey Kim** (Applied Artificial Intelligence), Sumin Kim (Global Economics),Hyemin Kim (Global Economics), Sungkyunkwan University

**My role (Jey Kim):** I led the project end to end. I chose the research question and the dataset, wrote all of the analysis code in this repository, and designed the poster.

**Recognition**
- Honorable Mention (장려상), 경인행정학회 student research conference, poster session (2026)
- Finalist, National Data Utilization Contest (국가데이터 활용대회, 2026)

[Poster (PDF, Korean)](poster.pdf) · [Detailed results (Korean)](analysis_results.md) · [Research plan (Korean)](research_plan.md) · [Notebook](code/analysis_notebook.ipynb)

## Outcome definition

| Group | Definition | N | Share |
|---|---|---:|---:|
| General | No isolation-risk condition | 13,103 | 86.8% |
| At risk | Limited outings or partial social disconnection | 1,884 | 12.5% |
| Isolated/withdrawn | Rare outings for six months or more, with no family or outside contact | 111 | 0.7% |

The main binary outcome combines the last two groups (N = 1,995; 13.1% weighted, 13.2% unweighted). Shares in the table are unweighted.

## Key findings

All findings are associations in cross-sectional data. Rates are survey-weighted and N is the unweighted respondent count, unless stated otherwise.

### 1. Prevalence rises with the number of structural risks

| Number of risks | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| N | 3,603 | 5,140 | 4,786 | 1,347 | 222 |
| At risk or withdrawn | 9.3% | 12.0% | 14.7% | 21.6% | 29.3% |

The rate with all four risks is about three times the rate with none.

![Weighted rate by number of risks, and main-effect odds ratios](figures/step2_risk_combo.png)

### 2. Unemployment with low education shows the largest excess risk

The survey-weighted additive interaction contrast, R11 - R10 - R01 + R00 (labelled RERI in the code), is +7.7 percentage points for unemployment with low education. It is smaller for four other pairs (+1.8 to +3.1) and negative for unemployment with low income (-6.4). These contrasts are not adjusted for covariates and have no confidence intervals in the notebook. `code/structural_risk_diagnostics.py` provides correlation, collinearity and model-adjusted checks.

![Pairwise combinations](figures/step2_combo_reri.png)

### 3. Associations are stronger at the severe-withdrawal boundary

A Brant-style test rejected equal effects across the two boundaries (chi-square(4) = 38.1, p < .001).

| Factor | Entry into risk or withdrawal: OR (95% CI) | Severe withdrawal: OR (95% CI) | Severe withdrawal: Firth OR, unweighted (check) |
|---|---|---|---:|
| Unemployment | 1.83 [1.61, 2.08] | 6.20 [3.61, 10.64] | 6.57 |
| Low education | 1.45 [1.31, 1.60] | 2.92 [1.87, 4.56] | 3.29 |
| Low income | 1.15 [1.01, 1.32] | 2.13 [1.23, 3.68] | 2.20 |
| Low household assets | 1.11 [1.00, 1.24] | 1.97 [1.27, 3.05] | 1.74 |

The first two OR columns are survey-weighted logistic regressions. The severe-withdrawal model controls for a capital-region indicator instead of all provinces, so ratios between columns are descriptive. The Firth column is a small-sample check without survey weights or region controls.

![Odds ratios at the two boundaries](figures/step2e_boundary_OR.png)

### 4. Subjective health and life satisfaction moderate the association

In interaction models with the cumulative risk score (Benjamini-Hochberg correction over five moderators), the interaction was below 1 for subjective health (OR 0.861, q < .001) and life satisfaction (OR 0.969, q = .040). Depression (q = .071), social trust and burnout did not pass q < .05.

### 5. Among at-risk youth, who is in strict withdrawal?

Within the 1,995 respondents (111 withdrawn), controlling for gender, age and burnout:

| Factor | Firth OR (unweighted) [95% CI] | Weighted logistic OR (sensitivity), p |
|---|---|---|
| Cumulative structural risk | 2.04 [1.68, 2.47] | 1.98, p < .001 |
| Life satisfaction | 0.85 [0.76, 0.95] | 0.84, p = .047 |
| Subjective health | 0.74 [0.58, 0.96] | 0.84, p = .249 |
| Social trust | 1.11 [1.00, 1.23] | 1.10, p = .158 |
| Depression (PHQ-9) | 1.03 [1.00, 1.07] | 1.05, p = .054 |

Only cumulative risk and, marginally, life satisfaction hold under survey weighting. Full output: [results/verify_weighted.txt](results/verify_weighted.txt).

## Methods

1. Random Forest with SHAP for exploratory screening (5-fold ROC-AUC 0.681, PR-AUC 0.263)
2. Cumulative risk score from four binary structural risks
3. Pairwise additive interaction contrasts
4. Brant-style test and boundary-specific logistic regression
5. Firth-penalised logistic regression (own implementation) for the small withdrawn group
6. Interaction models with false discovery rate correction

![SHAP importance by variable layer](figures/step1_shap_by_layer.png)

## Limitations

- Cross-sectional data: causal direction cannot be established. Health, satisfaction and depression may be consequences of withdrawal.
- Only 111 respondents meet the strict withdrawal definition.
- Variables were screened and tested on the same data, so p-values are exploratory.
- The Firth models ignore survey weights; their intervals use the Fisher information. Survey-weighted logistic models are reported alongside as the main or sensitivity estimates.
- People who are withdrawn may be less likely to answer surveys.

## Notes on the poster

`poster.pdf` is a post-presentation revision (December 2026). The version presented at the conference mixed weighted and unweighted figures. The revision aligns the poster with this page:

- Rates and regression estimates are survey-weighted (except the within-group Firth table), and N is the unweighted respondent count.
- The 2022 to 2024 increase reads +2.8 percentage points (about 2.2x), not 2.8x.
- Cumulative-risk rates are the weighted 9.3% to 29.3% (previously unweighted 9.5% to 32.0%).
- Severe-withdrawal odds ratios are weighted logistic estimates (6.20 and others), not unweighted Firth estimates.
- The second boundary is described as everyone else versus withdrawn, matching the model.
- Firth table intervals and p-values use the recomputed values in section 5, with the weighted sensitivity check noted.

Not yet re-verified against the source: the shares of reasons for limited outings, the decision-tree node values, and the cited cost (KRW 7 trillion per year) and population (about 490,000) estimates.

## Reproduce

The microdata is not redistributed here. See [data/README.md](data/README.md).

```bash
python -m pip install -r requirements.txt
# run code/analysis_notebook.ipynb
python code/structural_risk_diagnostics.py          # add --boot for bootstrap intervals
python code/verify_weighted.py                      # weighted and unweighted checks
```
