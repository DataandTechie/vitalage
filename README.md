# VitalAge

VitalAge is a local research demo that estimates 10-year mortality risk and a “biological age” from routine blood-test values.

I trained it on 23,094 US adults from the CDC’s NHANES surveys from 1999–2008, linked to death records through 2019. The data is public and de-identified. Nothing is sent to a server.

![Results](reports/results.png)

## What it found

The final test uses the later 2007–08 survey: 5,327 people, including 776 deaths.

| Model | AUC |
| --- | ---: |
| Age and sex only | 0.864 |
| Logistic regression | 0.904 |
| **VitalAge: calibrated XGBoost ensemble** | **0.908** |
| TabICL v2, without tuning | 0.908 |

The two AI/ML approaches tied, so the app uses XGBoost because it is fast and easier to explain. Age still does a lot of the work: among people aged 50–64, age and sex alone scored 0.615, while VitalAge scored 0.813.

## Run it

```bash
uv sync
uv run python -m vitalage.data
uv run python -m vitalage.train
uv run python -m vitalage.evaluate
uv run pytest
uv run python -m vitalage.app
```

Then open http://localhost:8765. The download and training steps are run once. The optional TabICL experiment is slower and downloads model weights.

## Method

- Train on 1999–2004, calibrate on 2005–06, and test on 2007–08.
- Define biological age as the age at which the average person of the same sex has the same predicted risk.
- Train with randomly hidden values so blank fields do not create extreme estimates.
- Show biological age only when at least 9 of 17 blood values are present.
- Use TreeSHAP values for approximate explanations.
- Keep race out of the model and use it only for an audit.

## Limits

This is research software, not medical advice or a medical device. It finds associations, not causes, and the data is old. It does not tell anyone what treatment to choose.

The model over-predicts for Mexican American participants, and the survey weights are not used, so the averages are not estimates of the whole US population. The test survey is also not perfectly untouched: I adjusted the biological-age curve and missing-value handling after an initial look; AUC changed from 0.907 to 0.908.

See `reports/metrics.json` for the subgroup results and full metrics.

Data: [NHANES](https://wwwn.cdc.gov/nchs/nhanes/) and the [NCHS linked mortality files](https://www.cdc.gov/nchs/linked-data/mortality-files/index.html).
