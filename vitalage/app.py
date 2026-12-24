"""Local web app. Binds to this machine only; nothing typed in is stored or sent anywhere."""
import json
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import ConfigDict, Field, create_model

from .data import FEATURES, ROOT, load, split
from .model import BINARY

# label, unit, lowest and highest accepted value
FIELDS = {
    "age": ("Age", "years", 20, 80), "bmi": ("BMI", "kg/m²", 10, 90), "waist": ("Waist", "cm", 45, 200),
    "sbp": ("Systolic pressure", "mmHg", 60, 280), "dbp": ("Diastolic pressure", "mmHg", 20, 160),
    "albumin": ("Albumin", "g/dL", 1, 6.5), "creatinine": ("Creatinine", "mg/dL", 0.1, 20),
    "glucose": ("Glucose", "mg/dL", 25, 700), "bun": ("Urea nitrogen (BUN)", "mg/dL", 1, 150),
    "uric_acid": ("Uric acid", "mg/dL", 0.3, 20), "alp": ("Alkaline phosphatase", "U/L", 5, 1500),
    "ggt": ("GGT", "U/L", 1, 2500), "crp": ("C-reactive protein", "mg/dL", 0, 35), "hba1c": ("HbA1c", "%", 2, 20),
    "total_chol": ("Total cholesterol", "mg/dL", 50, 800), "hdl": ("HDL cholesterol", "mg/dL", 5, 200),
    "wbc": ("White cells", "10³/µL", 0.5, 100), "lymph_pct": ("Lymphocytes", "%", 1, 95),
    "hemoglobin": ("Hemoglobin", "g/dL", 4, 22), "mcv": ("Red cell size (MCV)", "fL", 45, 140),
    "rdw": ("Red cell variation (RDW)", "%", 9, 40), "platelets": ("Platelets", "10³/µL", 3, 1100),
}
LABELS = {**{k: v[0] for k, v in FIELDS.items()}, "smoker": "Current smoker", "ex_smoker": "Former smoker",
          "diabetes": "Diabetes diagnosis", "heart_disease": "Heart disease or stroke", "cancer": "Past cancer", "male": "Sex"}

_REQUIRED = {"age", "male"}
_spec = {}
for f in FEATURES:
    lo, hi = (0, 1) if f in BINARY else FIELDS[f][2:]
    _spec[f] = (float, Field(ge=lo, le=hi)) if f in _REQUIRED else (float | None, Field(None, ge=lo, le=hi))
Person = create_model("Person", __config__=ConfigDict(extra="forbid", allow_inf_nan=False), **_spec)

app = FastAPI(title="VitalAge")
model = joblib.load(ROOT / "models" / "models.joblib")["vitalage"]
people = split(load())[2]


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/meta")
def meta():
    report = ROOT / "reports" / "metrics.json"
    return {"fields": {k: dict(label=v[0], unit=v[1], min=v[2], max=v[3], typical=model.ranges[k]) for k, v in FIELDS.items()},
            "metrics": json.loads(report.read_text()) if report.exists() else None}


@app.post("/api/predict")
def predict(person: Person):
    x = person.model_dump()
    if x["smoker"] and x["ex_smoker"]:
        raise HTTPException(422, "smoker and ex_smoker cannot both be 1")
    out = model.predict_one(x)
    for d in out["drivers"]:
        d["label"] = LABELS[d["feature"]]
    out["unusual"] = [LABELS[k] for k in FIELDS if x[k] is not None and k != "age"
                      and not model.ranges[k][0] <= x[k] <= model.ranges[k][2]]
    return out


@app.get("/api/participant")
def participant():
    """A random anonymous person from the held-out test survey, with what really happened to them."""
    r = people.sample(1).iloc[0]
    x = {f: (None if r[f] != r[f] else round(float(r[f]), 2)) for f in FEATURES}
    return {"person": x, "outcome": {"died_10y": bool(r.dead_10y), "years": round(float(r.months) / 12, 1)}}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
