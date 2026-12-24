# VitalAge

Predicts 10-year mortality risk and "biological age" from a routine check-up. Trained on real people:
23,094 US adults examined by the CDC's NHANES survey in 1999-2008, linked to death records through 2019.
Everything is free and runs locally. **Research demo, not a medical device.**

![Results](reports/results.png)

## Results on the held-out 2007-08 survey (5,327 people, 776 deaths)

| Model | AUC (95% CI) | Brier |
|---|---|---|
| Age + sex only | 0.864 (0.850-0.877) | 0.0900 |
| Spline logistic regression | 0.904 (0.892-0.915) | 0.0761 |
| **VitalAge**: 20 bootstrapped XGBoost models, calibrated | **0.908** (0.896-0.918) | **0.0746** |
| TabICL v2: pretrained tabular foundation model, no tuning | 0.908 (0.897-0.918) | 0.0750 |

- VitalAge and TabICL are statistically tied, and logistic regression is only 0.003 behind. The app uses VitalAge because it is fast and explainable.
- PhenoAge, a published blood-age formula, scores 0.886 on the same people (VitalAge: 0.908).
- Much of the overall AUC is just age. Among people aged 50-64, age + sex scores 0.615 and VitalAge 0.813.
- Each 5 years of "older than your age" goes with a 58% higher death rate (hazard ratio 1.58, 95% CI 1.52-1.63), after adjusting for age and sex.

## Run

```bash
uv sync
uv run python -m vitalage.data          # download from the CDC (62 files, ~139 MB, once) and build the table
uv run python -m vitalage.train         # about 1 minute
uv run python -m vitalage.tabicl_run    # optional; slow, downloads open weights from Hugging Face
uv run python -m vitalage.evaluate      # writes reports/
uv run pytest
uv run python -m vitalage.app           # http://localhost:8765
```

## Method

- **Split by time:** fit on 1999-2004, tune and calibrate on 2005-06, test on 2007-08.
- **Biological age:** the age at which the average person of the same sex has the same predicted risk.
- **Constraints:** risk can never fall with age, smoking, or a diabetes, heart disease or cancer diagnosis.
- **Blanks:** training includes copies with values randomly hidden, so risk stays calibrated when fields are blank.
  Biological age is shown only with at least 9 of the 17 blood values.
- **Explanations:** exact TreeSHAP values, converted to approximate years.
- Race is not an input; it is used only to audit performance.

## Limits

- Associations, not causes. Improving a number does not imply the predicted benefit.
- Over-predicts for Mexican American participants: deaths were 72% of the number predicted (52 deaths, so imprecise).
  Weakest ranking is for Black participants (AUC 0.881). See `reports/metrics.json`.
- Survey weights are not used, so averages describe the participants, not the US population.
- Data is from 1999-2008. Age is capped at 80, and some deaths may be missing from the linkage.
- The range shown in the app is disagreement between the 20 models, not the full uncertainty for one person.
- The biological-age reference curve was changed from a line to a curve after a first look at the test survey showed
  it was off-centre. The curve is fitted on 2005-06 data only. Handling of blanks was also added after that first look
  (AUC before and after: 0.907, 0.908). So the test survey is not perfectly untouched, though no setting was tuned on it.

Data: [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) and the
[NCHS linked mortality files](https://www.cdc.gov/nchs/linked-data/mortality-files/index.html), public and de-identified.
