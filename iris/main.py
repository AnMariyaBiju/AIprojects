# Backend

from pathlib import Path
import pickle

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Create API
app = FastAPI()


def _load_model():
    model_dir = Path(__file__).resolve().parent
    for candidate in (model_dir / "irismodel.pkl", model_dir / "model.pkl"):
        if candidate.exists():
            with candidate.open("rb") as file:
                return pickle.load(file)
    raise FileNotFoundError("No model file found in the project directory.")


model = _load_model()


def _softmax(logits):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _predict_iris(features):
    if isinstance(features, list):
        features = np.asarray(features, dtype=float)
    if features.ndim == 1:
        features = features.reshape(1, -1)

    weights_1 = np.asarray(model["w1"], dtype=float)
    bias_1 = np.asarray(model["b1"], dtype=float)
    weights_2 = np.asarray(model["w2"], dtype=float)
    bias_2 = np.asarray(model["b2"], dtype=float)

    hidden = np.maximum(0.0, (features @ weights_1) + bias_1)
    logits = (hidden @ weights_2) + bias_2
    probabilities = _softmax(logits)
    predicted_index = int(np.argmax(probabilities[0]))
    labels = ["setosa", "versicolor", "virginica"]
    return labels[predicted_index]


# Prediction API
@app.post("/predict")
def predict(
    payload: IrisInput | None = None,
    sepal_length: float | None = Query(default=None),
    sepal_width: float | None = Query(default=None),
    petal_length: float | None = Query(default=None),
    petal_width: float | None = Query(default=None),
):
    if payload is not None:
        sample = [
            payload.sepal_length,
            payload.sepal_width,
            payload.petal_length,
            payload.petal_width,
        ]
    else:
        if None in (sepal_length, sepal_width, petal_length, petal_width):
            raise HTTPException(
                status_code=422,
                detail="Provide iris measurements as either JSON body or query parameters.",
            )
        sample = [sepal_length, sepal_width, petal_length, petal_width]

    prediction = _predict_iris(sample)
    return {"prediction": prediction}