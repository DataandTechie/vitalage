"""Choose settings on the 2005-06 survey. The 2007-08 test survey is never touched here."""
import json

import joblib
import numpy as np
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score

from .data import FEATURES, ROOT, load, split
from .model import VitalAge, make_age_sex, make_spline_logistic

# Domain knowledge: predicted risk may only rise with these
MONOTONE = tuple(1 if f in ("age", "smoker", "ex_smoker", "diabetes", "heart_disease", "cancer") else 0 for f in FEATURES)


def try_params(p, tr, va):
    dtr, dva = xgb.DMatrix(tr[FEATURES], tr.dead_10y), xgb.DMatrix(va[FEATURES], va.dead_10y)
    b = xgb.train(p, dtr, 3000, evals=[(dva, "val")], early_stopping_rounds=60, verbose_eval=False)
    return b.best_score, b.best_iteration + 1, p


def main():
    tr, va, _ = split(load())
    rng = np.random.default_rng(7)
    grid = [dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist", nthread=2, eta=0.03,
                 monotone_constraints=MONOTONE, max_depth=int(rng.integers(2, 6)),
                 min_child_weight=float(rng.choice([1, 5, 15, 40])), subsample=float(rng.uniform(.5, 1)),
                 colsample_bytree=float(rng.uniform(.3, 1)), reg_lambda=float(10 ** rng.uniform(-1, 2)))
            for _ in range(32)]
    runs = sorted(Parallel(n_jobs=4)(delayed(try_params)(p, tr, va) for p in grid), key=lambda r: r[0])
    loss, rounds, params = runs[0]
    print(f"best XGBoost: val logloss {loss:.4f}, {rounds} trees, depth {params['max_depth']}")

    logits = {C: make_spline_logistic(C).fit(tr[FEATURES], tr.dead_10y) for C in (.001, .003, .01, .03, .1)}
    C = min(logits, key=lambda c: log_loss(va.dead_10y, logits[c].predict_proba(va[FEATURES])[:, 1]))
    base = make_age_sex().fit(tr[["age", "male"]], tr.dead_10y)
    va_model = VitalAge({**params, "nthread": 8}, rounds).fit(tr, tr.dead_10y, va, va.dead_10y)

    scores = {"age + sex": base.predict_proba(va[["age", "male"]])[:, 1],
              f"spline logistic (C={C})": logits[C].predict_proba(va[FEATURES])[:, 1],
              "VitalAge ensemble": va_model.predict_proba(va)}
    for k, p in scores.items():
        print(f"val  {k:28s} AUC {roc_auc_score(va.dead_10y, p):.4f}  logloss {log_loss(va.dead_10y, p):.4f}")
    print(f"clock: +{va_model.slope:.3f} log-odds per year; calibration a={va_model.a:.2f} b={va_model.b:.2f}")

    joblib.dump({"base": base, "logistic": logits[C], "vitalage": va_model}, ROOT / "models" / "models.joblib")
    (ROOT / "models" / "params.json").write_text(json.dumps({"xgb": params, "rounds": rounds, "logistic_C": C}, indent=1))


if __name__ == "__main__":
    main()
