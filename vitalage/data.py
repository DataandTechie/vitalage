"""Download NHANES 1999-2008 + linked death records from the CDC and build one table."""
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import truststore

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TABLE = ROOT / "data" / "nhanes.csv.gz"

NHANES = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
MORT = ("https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/"
        "NHANES_{a}_{b}_MORT_2019_PUBLIC.dat")

# The CDC renamed its lab files between cycles.
CYCLES = {
    1999: ["DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "LAB13", "LAB18", "LAB25", "LAB10", "LAB11"],
    2001: [f"{n}_B" for n in ["DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "L13", "L40", "L25", "L10", "L11"]],
    2003: [f"{n}_C" for n in ["DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "L13", "L40", "L25", "L10", "L11"]],
    2005: [f"{n}_D" for n in ["DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "TCHOL", "HDL", "BIOPRO", "CBC", "GHB", "CRP"]],
    2007: [f"{n}_E" for n in ["DEMO", "BMX", "BPX", "SMQ", "DIQ", "MCQ", "TCHOL", "HDL", "BIOPRO", "CBC", "GHB", "CRP"]],
}

# our name -> candidate NHANES variable names (first one present wins)
LABS = {
    "albumin": ["LBXSAL", "LBDSAL"],            # g/dL
    "creatinine": ["LBXSCR", "LBDSCR"],         # mg/dL
    "glucose": ["LBXSGL", "LBDSGL"],            # mg/dL, not necessarily fasting
    "bun": ["LBXSBU", "LBDSBU"],                # mg/dL
    "uric_acid": ["LBXSUA", "LBDSUA"],          # mg/dL
    "alp": ["LBXSAPSI", "LBDSAPSI"],            # U/L
    "ggt": ["LBXSGTSI", "LBDSGTSI"],            # U/L
    "crp": ["LBXCRP"],                          # mg/dL
    "hba1c": ["LBXGH"],                         # %
    "total_chol": ["LBXTC"],                    # mg/dL
    "hdl": ["LBDHDL", "LBXHDD", "LBDHDD"],      # mg/dL
    "wbc": ["LBXWBCSI"],                        # 1000/uL
    "lymph_pct": ["LBXLYPCT"],                  # %
    "hemoglobin": ["LBXHGB"],                   # g/dL
    "mcv": ["LBXMCVSI"],                        # fL
    "rdw": ["LBXRDW"],                          # %
    "platelets": ["LBXPLTSI"],                  # 1000/uL
}
BODY = {"bmi": ["BMXBMI"], "waist": ["BMXWAIST"]}
FEATURES = ["age", "male", *BODY, "sbp", "dbp", "smoker", "ex_smoker", "diabetes", "heart_disease", "cancer", *LABS]
HORIZON = 120  # months
MIN_LABS = 9    # of 17; fewer than this says too little about a person


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print("downloading", dest.name)
        tmp = dest.with_suffix(".part")
        # OS trust store: ftp.cdc.gov's chain does not verify against Python's default bundle
        ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with urllib.request.urlopen(url, timeout=120, context=ctx) as r:
            tmp.write_bytes(r.read())
        tmp.rename(dest)
    return dest


def pick(df, names):
    found = [n for n in names if n in df]
    if not found:
        raise KeyError(f"none of {names} present")
    return df[found[0]]


def yes(s):
    """NHANES coding: 1=yes, 2=no, 7/9=refused/unknown."""
    return s.map({1: 1.0, 2: 0.0})


def read_mortality(path):
    m = pd.read_fwf(path, colspecs=[(0, 6), (14, 15), (15, 16), (45, 48)],
                    names=["SEQN", "eligible", "died", "months"], na_values=["."])
    return m[m.eligible == 1].drop(columns="eligible")


def load_cycle(year):
    df = None
    for name in CYCLES[year]:
        part = pd.read_sas(fetch(NHANES.format(year=year, name=name), RAW / f"{name}.xpt"), format="xport")
        if df is not None:
            part = part[["SEQN", *[c for c in part if c not in df]]]
        df = part if df is None else df.merge(part, on="SEQN", how="left", validate="1:1")
    df = df.merge(read_mortality(fetch(MORT.format(a=year, b=year + 1), RAW / f"mort_{year}.dat")),
                  on="SEQN", how="inner", validate="1:1")
    df = df[(df.RIDAGEYR >= 20) & (df.RIDSTATR == 2)]

    out = pd.DataFrame({"seqn": df.SEQN.astype(int), "cycle": year})
    out["age"] = df.RIDAGEYR.clip(upper=80)  # top-coded at 85 before 2007, 80 after: harmonise
    out["male"] = (df.RIAGENDR == 1).astype(float)
    out["race"] = df.RIDRETH1.map({1: "Mexican American", 2: "Other Hispanic", 3: "White", 4: "Black", 5: "Other"})
    for k, v in {**BODY, **LABS}.items():
        out[k] = pick(df, v)
    out["sbp"] = df[[f"BPXSY{i}" for i in (1, 2, 3)]].mean(axis=1)
    out["dbp"] = df[[f"BPXDI{i}" for i in (1, 2, 3)]].mask(lambda d: d < 1).mean(axis=1)  # 0 = not heard (SAS zeros load as ~1e-79)
    ever = yes(df.SMQ020)
    now = df.SMQ040.map({1: 1.0, 2: 1.0, 3: 0.0})
    out["smoker"] = now.where(ever == 1, ever)          # never-smokers -> 0
    out["ex_smoker"] = (1 - now).where(ever == 1, ever)
    out["diabetes"] = yes(df.DIQ010.replace(3, 2))       # 3 = borderline
    out["heart_disease"] = pd.concat([yes(df[f"MCQ160{c}"]) for c in "BCEF"], axis=1).max(axis=1)
    out["cancer"] = yes(df.MCQ220)
    # CDC-documented corrections that make creatinine comparable between cycles
    if year == 1999:
        out["creatinine"] = 1.013 * out.creatinine + 0.147
    elif year == 2005:
        out["creatinine"] = 0.978 * out.creatinine - 0.016
    out["died"], out["months"] = df.died, df.months
    return out


def download_all():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(NHANES.format(year=y, name=n), RAW / f"{n}.xpt") for y, names in CYCLES.items() for n in names]
    jobs += [(MORT.format(a=y, b=y + 1), RAW / f"mort_{y}.dat") for y in CYCLES]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda j: fetch(*j), jobs))


def build():
    download_all()
    df = pd.concat([load_cycle(y) for y in CYCLES], ignore_index=True)
    steps = {"examined adults 20+ with death-record linkage": len(df)}
    df = df[df[list(LABS)].notna().sum(axis=1) >= MIN_LABS]
    steps[f"with at least {MIN_LABS} of {len(LABS)} blood values"] = len(df)
    df = df[df.months.notna() & ((df.died == 1) | (df.months >= HORIZON))]
    steps["with a known 10-year outcome"] = len(df)
    df["dead_10y"] = ((df.died == 1) & (df.months <= HORIZON)).astype(int)
    df.to_csv(TABLE, index=False)
    return df, steps


def load():
    return pd.read_csv(TABLE) if TABLE.exists() else build()[0]


def split(df):
    """Temporal split: learn from the past, tune on the next survey, test on the latest."""
    return df[df.cycle <= 2003], df[df.cycle == 2005], df[df.cycle == 2007]


if __name__ == "__main__":
    d, steps = build()
    for k, v in steps.items():
        print(f"{v:>7,}  {k}")
    print(d.groupby("cycle").agg(n=("age", "size"), age=("age", "mean"), deaths=("dead_10y", "sum"), rate=("dead_10y", "mean"),
                                 max_followup=("months", "max")).round(3))
    print(d.groupby("cycle")[list(LABS)].median().T)
    print(d[FEATURES].isna().mean().round(3).to_string())
    print(d[FEATURES].describe(percentiles=[.01, .99]).T[["min", "1%", "50%", "99%", "max"]].round(2))
