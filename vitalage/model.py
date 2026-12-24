"""Risk models, the biological-age clock, and single-person prediction."""
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from .data import FEATURES, LABS, MIN_LABS

BINARY = ["male", "smoker", "ex_smoker", "diabetes", "heart_disease", "cancer"]
SKEWED = ["creatinine", "glucose", "bun", "alp", "ggt", "crp", "hba1c", "wbc", "hdl", "rdw"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _log_skewed(X):
    X = X.copy()
    X[SKEWED] = np.log(X[SKEWED].clip(lower=1e-2))
    return X


def make_age_sex():
    return LogisticRegression(C=1e3)


def make_spline_logistic(C=0.02):
    from sklearn.compose import ColumnTransformer
    cont = [f for f in FEATURES if f not in BINARY]
    prep = ColumnTransformer([
        ("cont", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               SplineTransformer(n_knots=4, degree=3, extrapolation="linear"), StandardScaler()), cont),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY)])
    return make_pipeline(FunctionTransformer(_log_skewed), prep, LogisticRegression(C=C, max_iter=3000))


def pheno_age_score(df):
    """Levine 2018 PhenoAge linear predictor (published coefficients, fitted by others on NHANES III)."""
    return (-19.907 - 0.0336 * df.albumin * 10 + 0.0095 * df.creatinine * 88.42 + 0.1953 * df.glucose / 18.016
            + 0.0954 * np.log(df.crp.clip(lower=0.01)) - 0.0120 * df.lymph_pct + 0.0268 * df.mcv
            + 0.3306 * df.rdw + 0.00188 * df.alp + 0.0554 * df.wbc + 0.0804 * df.age)


class VitalAge:
    """Calibrated bootstrap ensemble of gradient-boosted trees plus a biological-age clock.

    Biological age = the age at which the average person of the same sex has the same predicted risk.
    """

    def __init__(self, params, rounds, n_boot=20):
        self.params, self.rounds, self.n_boot = params, rounds, n_boot

    def fit(self, X, y, X_cal, y_cal, seed=0):
        X, y = X[FEATURES], np.asarray(y)
        rng = np.random.default_rng(seed)
        self.boosters = []
        for i in range(self.n_boot):
            idx = rng.integers(0, len(X), len(X))
            full = X.iloc[idx].to_numpy(float)
            # Labs are rarely missing in the survey but users leave blanks, so also learn from copies
            # with a random share of values hidden. Otherwise "blank" gets an arbitrary effect.
            hidden = full.copy()
            hide = rng.random(full.shape) < rng.random((len(full), 1))
            hide[:, [FEATURES.index("age"), FEATURES.index("male")]] = False
            hidden[hide] = np.nan
            d = xgb.DMatrix(np.r_[full, hidden], np.r_[y[idx], y[idx]], feature_names=FEATURES,
                            weight=np.r_[np.ones(len(full)), np.full(len(full), 0.5)])
            self.boosters.append(xgb.train({**self.params, "seed": i}, d, self.rounds))
        raw = self._raw(X_cal).mean(0)
        platt = LogisticRegression(C=1e6).fit(raw[:, None], y_cal)
        self.a, self.b = float(platt.intercept_[0]), float(platt.coef_[0, 0])
        # Clock reference: mean log-odds as a curve in age plus a sex offset, on calibration people.
        # Age 80 means "80 or older" in this data, so those people cannot anchor the curve.
        z, k = self.a + self.b * raw, (X_cal.age < 80).to_numpy()
        age, male = X_cal.age.to_numpy()[k], X_cal.male.to_numpy()[k]
        c2, c1, c0, self.male_offset = np.linalg.lstsq(np.c_[age**2, age, np.ones_like(age), male], z[k], rcond=None)[0]
        self.age_grid = np.arange(18, 110.5, 0.5)
        g = np.minimum(self.age_grid, 80)
        self.z_grid = c2 * g**2 + c1 * g + c0 + (self.age_grid - g) * (2 * c2 * 80 + c1)  # straight past 80
        if (np.diff(self.z_grid) <= 0).any():
            raise RuntimeError("reference risk must rise with age")
        self.slope = float((np.interp(80, self.age_grid, self.z_grid) - self.z_grid[0]) / 62)
        self.ranges = {f: [float(v) for v in X[f].quantile([.005, .5, .995])] for f in FEATURES}
        return self

    def _raw(self, X):
        d = xgb.DMatrix(X[FEATURES].astype(float))
        return np.stack([b.predict(d, output_margin=True) for b in self.boosters])

    def predict_proba(self, X):
        return sigmoid(self.a + self.b * self._raw(X).mean(0))

    def _to_age(self, z, male):
        return np.interp(z - self.male_offset * np.asarray(male), self.z_grid, self.age_grid)

    def bio_age(self, X):
        return self._to_age(logit(self.predict_proba(X)), X.male.to_numpy())

    def explain(self, X):
        """Exact TreeSHAP in log-odds, averaged over the ensemble, converted to years at the clock's average slope."""
        d = xgb.DMatrix(X[FEATURES].astype(float))
        phi = np.mean([b.predict(d, pred_contribs=True) for b in self.boosters], axis=0)[:, :-1]
        return pd.DataFrame(phi * self.b / self.slope, columns=FEATURES, index=X.index)

    def predict_one(self, person):
        X = pd.DataFrame([{f: person.get(f) for f in FEATURES}]).astype(float)
        if X[["age", "male"]].isna().any(axis=None):
            raise ValueError("age and male are required")
        z = self.a + self.b * self._raw(X)[:, 0]
        male = X.male.to_numpy()
        lo, hi = np.quantile(z, [.05, .95])
        phi = self.explain(X).iloc[0].drop(["age", "male"])
        # With few labs the risk is the average for the age, which sits above the typical person's
        # because a few very ill people raise it. Read as a biological age that would look falsely old.
        enough = int(X[list(LABS)].notna().sum(axis=1).iloc[0]) >= MIN_LABS
        return {
            "enough_labs": enough,
            "risk": float(sigmoid(z.mean())), "risk_low": float(sigmoid(lo)), "risk_high": float(sigmoid(hi)),
            **{k: float(self._to_age(v, male)[0]) if enough else None
               for k, v in (("bio_age", z.mean()), ("bio_low", lo), ("bio_high", hi))},
            "drivers": [{"feature": f, "years": float(v), "given": bool(X[f].notna().iloc[0])}
                        for f, v in phi.sort_values(key=abs, ascending=False).items()],
        }
