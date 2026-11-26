from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "random_forest_model.joblib"
EVALUATION_PATH = BASE_DIR / "model_evaluation.json"

FEATURES = [
    "phValue",
    "tdsPPM",
    "turbidityNTU",
    "photodiodeSignal"
]

model = None
model_error = None

try:
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    else:
        model_error = "Model file not found"
except Exception as exc:
    model_error = type(exc).__name__


class SensorReading(BaseModel):
    ph_value: Optional[float] = Field(default=None, ge=0, le=14)
    tds_ppm: Optional[float] = Field(default=None, ge=0)
    turbidity_ntu: Optional[float] = Field(default=None, ge=0)
    optical_signal: Optional[float] = Field(default=None, ge=0)


def validate_reading(reading):
    problems = []

    values = [
        reading.ph_value,
        reading.tds_ppm,
        reading.turbidity_ntu,
        reading.optical_signal
    ]

    names = [
        "Calibrated pH",
        "Calibrated TDS",
        "Calibrated turbidity",
        "Calibrated optical signal"
    ]

    for name, value in zip(names, values):
        if value is None:
            problems.append(f"{name} unavailable")
        elif not np.isfinite(value):
            problems.append(f"{name} is not a finite number")

    return problems


def make_prediction(reading):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Random Forest model unavailable: {model_error}"
        )

    problems = validate_reading(reading)

    if problems:
        return {
            "prediction_status": "unavailable",
            "microplastic_detected": None,
            "probability": None,
            "unit": "%",
            "problems": problems
        }

    features = pd.DataFrame([{
        "phValue": reading.ph_value,
        "tdsPPM": reading.tds_ppm,
        "turbidityNTU": reading.turbidity_ntu,
        "photodiodeSignal": reading.optical_signal
    }], columns=FEATURES)

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        raise HTTPException(
            status_code=500,
            detail="Model does not contain the microplastic-present class"
        )

    present_probability = float(probabilities[classes.index(1)])
    absent_probability = 1.0 - present_probability
    predicted_class = int(model.predict(features)[0])

    return {
        "prediction_status": "experimental",
        "model": "Random Forest Classifier",
        "dataset_type": "SYNTHETIC",
        "laboratory_validated": False,
        "real_world_accuracy_validated": False,
        "microplastic_detected": bool(predicted_class == 1),
        "probability": round(present_probability * 100, 2),
        "absent_probability": round(absent_probability * 100, 2),
        "unit": "%",
        "interpretation": (
            "Experimental probability from a model trained on simulated "
            "data; not a confirmed microplastic measurement."
        )
    }


app = FastAPI(
    title="SOOKSHMA-DRISHTI API",
    description="Water monitoring and experimental microplastic prediction",
    version="2.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost",
        "http://127.0.0.1",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "https://microplastic-detection-46647.web.app",
        "https://microplastic-detection-46647.firebaseapp.com"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


@app.get("/")
def home():
    return {
        "project": "SOOKSHMA-DRISHTI",
        "message": "Deployment-ready prediction API is running",
        "version": "2.1.0"
    }


@app.get("/api/health")
def health():
    return {
        "status": "healthy" if model is not None else "degraded",
        "backend": "FastAPI",
        "model_file_exists": MODEL_PATH.exists(),
        "model_loaded": model is not None,
        "firebase_access": "Website sends readings to the API"
    }


@app.get("/api/model-status")
def model_status():
    evaluation = {}

    if EVALUATION_PATH.exists():
        with open(EVALUATION_PATH, encoding="utf-8") as file:
            evaluation = json.load(file)

    return {
        "model_name": "Random Forest Classifier",
        "model_file_exists": MODEL_PATH.exists(),
        "model_loaded": model is not None,
        "training_status": (
            "trained_on_synthetic_data" if model is not None
            else "unavailable"
        ),
        "prediction_status": (
            "experimental" if model is not None else "unavailable"
        ),
        "dataset_type": "SYNTHETIC",
        "laboratory_validated": False,
        "evaluation": evaluation
    }


@app.post("/api/predict")
def predict(reading: SensorReading):
    return make_prediction(reading)


@app.get("/api/firebase/sensor")
def firebase_sensor():
    raise HTTPException(
        status_code=410,
        detail="Firebase readings are supplied by the website, not read by this API."
    )


@app.get("/api/predict/latest")
def predict_latest():
    raise HTTPException(
        status_code=410,
        detail="Send the latest calibrated Firebase readings to POST /api/predict."
    )
