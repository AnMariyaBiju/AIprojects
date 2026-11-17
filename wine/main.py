
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import pickle

app = FastAPI()

MODEL_PATH = Path(__file__).with_name("modelwine.pkl")

with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)


# Input features
class WineInput(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    sulphates: float
    alcohol: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float


# Home route
@app.get("/")
def home():
    return {
        "message": "Wine Quality Prediction API is running"
    }


# Prediction route
@app.post("/predict")
def predict(data: WineInput):

    input_data = pd.DataFrame([{
        "fixed acidity": data.fixed_acidity,
        "volatile acidity": data.volatile_acidity,
        "citric acid": data.citric_acid,
        "residual sugar": data.residual_sugar,
        "chlorides": data.chlorides,
        "free sulfur dioxide": data.free_sulfur_dioxide,
        "total sulfur dioxide": data.total_sulfur_dioxide,
        "density": data.density,
        "pH": data.pH,
        "sulphates": data.sulphates,
        "alcohol": data.alcohol
    }])

    # Predict wine quality
    prediction = model.predict(input_data)[0]

    return {
        "prediction": float(prediction)
    }
