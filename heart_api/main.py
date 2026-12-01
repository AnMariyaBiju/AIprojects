import logging
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------- Logging setup ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Heart Disease Prediction API")

# ---------- Load model ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "bagging_model.pkl"

try:
    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)
    logger.info("Bagging model loaded successfully")
except Exception as e:
    model = None
    logger.exception("Could not load model: %s", e)


# ---------- Input validation ----------
class HeartDiseaseInput(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1, description="0 or 1, using the dataset's encoding")
    cp: int = Field(ge=0, le=3, description="Chest pain type: encoded 0-3")
    trestbps: float = Field(ge=50, le=250, description="Resting blood pressure")
    chol: float = Field(ge=0, le=700, description="Serum cholesterol")
    fbs: int = Field(ge=0, le=1, description="Fasting blood sugar: 0 or 1")
    restecg: int = Field(ge=0, le=2, description="Resting ECG: encoded 0-2")
    thalach: float = Field(ge=40, le=250, description="Maximum heart rate achieved")
    exang: int = Field(ge=0, le=1, description="Exercise-induced angina: 0 or 1")
    oldpeak: float = Field(ge=0, le=10, description="ST depression")
    slope: int = Field(ge=0, le=2, description="Slope: encoded 0-2")
    ca: int = Field(ge=0, le=4, description="Number of major vessels: encoded 0-4")
    thal: int = Field(ge=0, le=3, description="Thalassemia: dataset-encoded value 0-3")


FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]



@app.get("/")
def home():
    return {
        "message": "Heart Disease Prediction API is running",
        "model": "Bagging Classifier",
        "required_features": FEATURE_ORDER,
    }


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(data: HeartDiseaseInput):
    logger.info("Heart disease prediction request received")

    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available")

    try:
        # Preserve the exact feature names and order used during training.
        input_data = pd.DataFrame(
            [[getattr(data, feature) for feature in FEATURE_ORDER]],
            columns=FEATURE_ORDER,
        )

        prediction = int(model.predict(input_data)[0])

        probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            classes = list(model.classes_)
            if 1 in classes:
                probability = float(probabilities[classes.index(1)])

    except Exception as e:
        logger.exception("Prediction failed: %s", e)
        raise HTTPException(status_code=500, detail="Prediction failed")

    # Assumes the training target uses 1 = heart disease and 0 = no heart disease.
    result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease Detected"
    logger.info("Prediction completed: %s", result)

    response = {
        "prediction": result,
        "outcome": prediction,
    }
    if probability is not None:
        response["heart_disease_probability"] = round(probability, 4)
        response["no_heart_disease_probability"] = round(1.0 - probability, 4)

    return response
