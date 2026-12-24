import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vitalage.data import FEATURES, HORIZON, LABS, MIN_LABS, ROOT, load, read_mortality, split
from vitalage.evaluate import auc
from vitalage.model import pheno_age_score


@pytest.fixture(scope="session")
def df():
    return load()


@pytest.fixture(scope="session")
def model():
    return joblib.load(ROOT / "models" / "models.joblib")["vitalage"]


@pytest.fixture(scope="session")
def client():
    from vitalage.app import app
    return TestClient(app)


# ---- data
def test_no_person_is_in_two_splits(df):
    ids = [set(s.seqn) for s in split(df)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert df.seqn.is_unique and sum(map(len, ids)) == len(df)


def test_outcome_label(df):
    assert (df.dead_10y == ((df.died == 1) & (df.months <= HORIZON))).all()
    assert (df[df.died == 0].months >= HORIZON).all(), "every survivor must be followed for the full 10 years"


def test_outcome_not_in_features():
    assert not {"died", "months", "dead_10y", "seqn", "cycle", "race"} & set(FEATURES)


def test_mortality_columns(tmp_path):
    line = list(" " * 48)
    line[0:6], line[14], line[15], line[45:48] = "000042", "1", "1", " 77"
    p = tmp_path / "m.dat"
    p.write_text("".join(line) + "\n")
    r = read_mortality(p).iloc[0]
    assert (r.SEQN, r.died, r.months) == (42, 1, 77)


def test_labs_comparable_across_surveys(df):
    med = df.groupby("cycle")[["albumin", "creatinine", "mcv", "rdw", "hba1c", "total_chol"]].median()
    assert ((med.max() / med.min()) < 1.12).all()
    assert df.dbp.min() >= 1


# ---- model
def test_auc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 500), rng.integers(0, 20, 500)
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_held_out_performance(df, model):
    te = split(df)[2]
    y, p = te.dead_10y.to_numpy(), model.predict_proba(te)
    assert auc(y, p) > 0.89
    assert auc(y, p) > auc(y, te.age) + 0.02
    assert 0.85 < y.mean() / p.mean() < 1.15


def test_shuffled_labels_give_chance(df):
    """If the pipeline leaked the outcome, a model trained on scrambled outcomes would still score."""
    import xgboost as xgb
    tr, _, te = split(df)
    y = np.random.default_rng(0).permutation(tr.dead_10y.to_numpy())
    b = xgb.train({"objective": "binary:logistic", "max_depth": 2, "eta": .1, "nthread": 4}, xgb.DMatrix(tr[FEATURES], y), 100)
    assert abs(auc(te.dead_10y.to_numpy(), b.predict(xgb.DMatrix(te[FEATURES]))) - 0.5) < 0.12


def test_risk_never_falls_with_age_or_smoking(df, model):
    X = split(df)[2][FEATURES].head(200)
    ps = [model.predict_proba(X.assign(age=float(a))) for a in range(20, 81, 5)]
    assert (np.diff(ps, axis=0) >= -1e-9).all()
    assert (model.predict_proba(X.assign(smoker=1., ex_smoker=0.)) >= model.predict_proba(X.assign(smoker=0., ex_smoker=0.)) - 1e-9).all()


def test_clock_is_centred(df, model):
    """The average person of each age should come out at about their own age."""
    va = split(df)[1]
    va = va[va.age < 80]
    gap = model.bio_age(va) - va.age
    for lo, hi in ((20, 35), (35, 50), (50, 65), (65, 80)):
        assert abs(gap[(va.age >= lo) & (va.age < hi)].mean()) < 2.5


def test_blank_values_are_neutral(df, model):
    """Leaving everything but age and sex blank should do as well as a model that only knows age and sex."""
    te = split(df)[2]
    blank = te[FEATURES].copy()
    blank[[f for f in FEATURES if f not in ("age", "male")]] = np.nan
    y, p = te.dead_10y.to_numpy(), model.predict_proba(blank)
    assert auc(y, p) > auc(y, te.age) - 0.01
    assert 0.8 < y.mean() / p.mean() < 1.2


def test_biological_age_needs_enough_labs(df, model):
    """Withheld below the minimum; at the minimum it must still be centred on real age."""
    labs = list(LABS)
    assert model.predict_one({"age": 25, "male": 0})["bio_age"] is None
    te = split(df)[2]
    te = te[te.age < 80].copy()
    rng = np.random.default_rng(0)
    vals = te[labs].to_numpy()
    order = rng.random(vals.shape).argsort(axis=1)
    np.put_along_axis(vals, order[:, :len(labs) - MIN_LABS], np.nan, axis=1)
    te[labs] = vals
    gap = model.bio_age(te) - te.age
    for lo, hi in ((20, 35), (35, 50), (50, 65), (65, 80)):
        assert abs(gap[(te.age >= lo) & (te.age < hi)].mean()) < 3


def test_explanations_add_up(df, model):
    X = split(df)[2].head(50)
    z = model._raw(X).mean(0) * model.b / model.slope
    rest = z - model.explain(X).sum(axis=1).to_numpy()
    assert np.ptp(rest) < 1e-2


def test_phenoage_formula():
    import pandas as pd
    p = pd.DataFrame([dict(albumin=4.5, creatinine=.9, glucose=90, crp=.1, lymph_pct=30, mcv=90, rdw=13, alp=60, wbc=6, age=50)])
    m = 1 - np.exp(-1.51714 * np.exp(pheno_age_score(p)) / .0076927)
    age = 141.50225 + np.log(-.00553 * np.log(1 - m)) / .090165
    assert 38 < age.iloc[0] < 52


# ---- app
def test_predict_with_only_age_and_sex(client):
    r = client.post("/api/predict", json={"age": 60, "male": 1}).json()
    assert 0 < r["risk_low"] <= r["risk"] <= r["risk_high"] < 1
    assert r["enough_labs"] is False and r["bio_age"] is None


def test_sick_profile_scores_older(client):
    base = {"age": 60, "male": 0, "smoker": 0, "ex_smoker": 0, "albumin": 4.5, "rdw": 12.3, "crp": .1, "creatinine": .8,
            "glucose": 90, "wbc": 6, "mcv": 90, "hba1c": 5.4, "total_chol": 190}
    sick = {**base, "smoker": 1, "albumin": 3.4, "rdw": 16, "crp": 2, "heart_disease": 1}
    a, b = (client.post("/api/predict", json=p).json()["bio_age"] for p in (base, sick))
    assert b > a + 10
    r = client.post("/api/predict", json=base).json()
    assert r["bio_low"] <= r["bio_age"] <= r["bio_high"]


@pytest.mark.parametrize("bad", [{"male": 1}, {"age": 5, "male": 1}, {"age": 50, "male": 1, "albumin": 45},
                                 {"age": 50, "male": 1, "nonsense": 1}, {"age": 50, "male": 1, "smoker": 1, "ex_smoker": 1}])
def test_bad_input_is_rejected(client, bad):
    assert client.post("/api/predict", json=bad).status_code == 422


def test_real_participant_round_trip(client):
    for _ in range(25):
        assert client.post("/api/predict", json=client.get("/api/participant").json()["person"]).status_code == 200
