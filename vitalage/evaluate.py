"""Score every model on the held-out 2007-08 survey; write reports/metrics.json and figures."""
import json
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_curve

from .data import FEATURES, ROOT, load, split
from .model import logit, pheno_age_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "reports"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def auc(y, s):
    r, n1 = rankdata(s), y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def calibration(y, p):
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    return {"slope": float(lr.coef_[0, 0]), "observed_over_expected": float(y.mean() / p.mean())}


def boot(y, S, seed, reps):
    rng, out = np.random.default_rng(seed), []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        out.append([auc(y[i], S[i, k]) for k in range(S.shape[1])])
    return out


def ci(v):
    return [float(x) for x in np.quantile(v, [.025, .975])]


def main():
    warnings.filterwarnings("ignore")
    _, _, te = split(load())
    te = te.reset_index(drop=True)
    y = te.dead_10y.to_numpy()
    m = joblib.load(ROOT / "models" / "models.joblib")
    va = m["vitalage"]

    preds = {"Age + sex only": m["base"].predict_proba(te[["age", "male"]])[:, 1],
             "Spline logistic": m["logistic"].predict_proba(te[FEATURES])[:, 1],
             "VitalAge (XGBoost ensemble)": va.predict_proba(te)}
    icl = ROOT / "models" / "tabicl_preds.csv"
    if icl.exists():
        preds["TabICL v2 (foundation model)"] = te[["seqn"]].merge(pd.read_csv(icl), on="seqn", validate="1:1").p.to_numpy()
    names = list(preds)
    S = np.c_[tuple(preds.values())]
    B = np.array(sum(Parallel(n_jobs=8)(delayed(boot)(y, S, s, 125) for s in range(8)), []))
    ref = names.index("VitalAge (XGBoost ensemble)")
    res = {"test": {"survey": "NHANES 2007-2008", "n": len(y), "deaths": int(y.sum())}, "models": {}}
    for k, n in enumerate(names):
        p = preds[n]
        res["models"][n] = {"auc": auc(y, p), "auc_ci": ci(B[:, k]), "vitalage_minus_this_ci": ci(B[:, ref] - B[:, k]),
                            "avg_precision": float(average_precision_score(y, p)),
                            "brier": float(brier_score_loss(y, p)), **calibration(y, p)}

    # Published competitor, on people with all nine of its biomarkers
    ph = pheno_age_score(te)
    ok = ph.notna().to_numpy()
    Bp = np.array(boot(y[ok], np.c_[ph[ok], S[ok, ref]], 1, 500))
    res["phenoage_comparison"] = {"n": int(ok.sum()), "phenoage_auc": auc(y[ok], ph[ok]), "vitalage_auc": auc(y[ok], S[ok, ref]),
                                  "difference_ci": ci(Bp[:, 1] - Bp[:, 0])}

    # Age is an easy win. Does the model separate people of similar age?
    bands = pd.cut(te.age, [19, 49, 64, 74, 80], labels=["20-49", "50-64", "65-74", "75+"])
    res["within_age_band"] = {b: {"n": int((i := (bands == b).to_numpy()).sum()), "deaths": int(y[i].sum()),
                                  "age_sex_auc": auc(y[i], S[i, 0]), "vitalage_auc": auc(y[i], S[i, ref])}
                              for b in bands.cat.categories}
    groups = {**{r: te.race == r for r in te.race.unique()}, "Men": te.male == 1, "Women": te.male == 0}
    res["subgroups"] = {g: {"n": int(i.sum()), "deaths": int(y[i].sum()), "auc": auc(y[i.to_numpy()], S[i, ref]),
                            "observed_over_expected": float(y[i].mean() / S[i, ref].mean())} for g, i in groups.items()}

    # Biological-age gap vs actual survival, adjusting for calendar age and sex
    te["bio"] = va.bio_age(te)
    te["gap"] = te.bio - te.age
    cph = CoxPHFitter().fit(te.assign(gap5=te.gap / 5)[["gap5", "age", "male", "months", "died"]], "months", "died")
    res["bio_age_gap"] = {"hazard_ratio_per_5_years": float(np.exp(cph.params_["gap5"])),
                          "ci": [float(v) for v in np.exp(cph.confidence_intervals_.loc["gap5"])],
                          "gap_sd_years": float(te.gap.std()), "median_gap": float(te.gap.median()),
                          "corr_with_age": float(te.bio.corr(te.age))}
    mid = te[te.age.between(50, 70)]
    group = pd.cut(mid.gap, [-99, -5, 5, 99], labels=["5+ years younger", "within 5 years", "5+ years older"])
    res["survival_50_to_70"] = {g: {"n": int((group == g).sum()), "mean_age": float(mid.age[group == g].mean()),
                                    "died_10y": float(mid.dead_10y[group == g].mean())} for g in group.cat.categories}
    res["global_importance_years"] = va.explain(te).abs().mean().sort_values(ascending=False).round(3).to_dict()
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))

    # ---- figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
                         "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.titlelocation": "left", "axes.titleweight": "bold", "grid.color": GRID, "legend.frameon": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for n, c in ((names[ref], BLUE), (names[0], GRAY)):
        f, t, _ = roc_curve(y, preds[n])
        ax[0].plot(f, t, color=c, lw=2, label=f"{n}  AUC {res['models'][n]['auc']:.3f}")
    ax[0].set(title="Ranks who dies within 10 years", xlabel="False alarm rate", ylabel="Deaths caught")
    ax[0].legend(loc="lower right")
    q = pd.qcut(S[:, ref], 10, labels=False)
    x, o = [S[q == i, ref].mean() for i in range(10)], [y[q == i].mean() for i in range(10)]
    ax[1].plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--")
    ax[1].plot(x, o, "o", color=BLUE, ms=8, mec="white", mew=2)
    ax[1].set(title="Predicted risk vs what happened (deciles)", xlabel="Predicted 10-year risk", ylabel="Share who died",
              xlim=(-.02, .85), ylim=(-.02, .85))
    for g, c in zip(group.cat.categories, (AQUA, BLUE, ORANGE)):
        km = KaplanMeierFitter().fit(mid.months[group == g] / 12, mid.died[group == g]).survival_function_.loc[:10.01]
        ax[2].plot(km.index, km.iloc[:, 0], color=c, lw=2, drawstyle="steps-post")
        ax[2].text(10.15, km.iloc[-1, 0], g, va="center", color=INK, fontsize=9)
    ax[2].set(title="Survival, ages 50-70, by biological-age gap", xlabel="Years after blood test", ylabel="Share alive", xlim=(0, 10))
    for a in ax:
        a.grid(lw=.6)
        a.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "results.png", dpi=150, bbox_inches="tight", facecolor="white")
    print(json.dumps({k: v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
