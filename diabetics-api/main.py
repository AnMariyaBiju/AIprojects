import logging
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
# ---------- Logging setup ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),            # show in terminal
        logging.FileHandler("api.log"),     # also save to api.log
    ],
)
logger = logging.getLogger(__name__)




app = FastAPI()




# ---------- Load model (with error handling) ----------
try:
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    logger.info("Model loaded successfully")
except Exception as e:
    model = None
    logger.error(f"Could not load model: {e}")




# ---------- Input validation ----------
class DiabetesInput(BaseModel):
    Pregnancies: float = Field(ge=0, le=20)
    Glucose: float = Field(ge=0, le=300)
    BloodPressure: float = Field(ge=0, le=200)
    SkinThickness: float = Field(ge=0, le=100)
    Insulin: float = Field(ge=0, le=900)
    BMI: float = Field(ge=0, le=70)
    DiabetesPedigreeFunction: float = Field(ge=0, le=3)
    Age: float = Field(ge=1, le=120)




@app.get("/")
def home():
    return {"message": "Diabetes Prediction API is running"}




@app.post("/predict")
def predict(data: DiabetesInput):
    logger.info("Prediction request received")


    # Error handling 1: model not loaded
    if model is None:
        logger.error("Prediction failed: model is not loaded")
        raise HTTPException(status_code=503, detail="Model not available")


    # Error handling 2: anything unexpected while predicting
    try:
        input_data = pd.DataFrame([data.model_dump()])
        prediction = int(model.predict(input_data)[0])
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")


    result = "Diabetes Detected" if prediction == 1 else "No Diabetes Detected"
    logger.info(f"Prediction done: {result}")


    return {"prediction": result, "outcome": prediction}