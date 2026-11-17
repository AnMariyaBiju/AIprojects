from pathlib import Path
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path(__file__).with_name("wine.xlsx")
MODEL_PATH = Path(__file__).with_name("modelwine.pkl")
FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TARGET = "quality"


def main():
    data = pd.read_excel(DATA_PATH)
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    training_data = data[required_columns].dropna()
    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(training_data[FEATURES], training_data[TARGET])

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(model, model_file)

    print(f"Trained on {len(training_data)} rows; saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
