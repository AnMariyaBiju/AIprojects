# Frontend
import streamlit as st
import requests

# Application title
st.title("Iris Dataset Prediction")
st.write("Enter details below")

# Input fields
sepal_length = st.number_input("sepal_length", min_value=0.0, max_value=20.0, value=1.0, step=0.1)
sepal_width = st.number_input("sepal_width", min_value=0.0, max_value=20.0, value=1.0, step=0.1)
petal_length = st.number_input("petal_length", min_value=0.0, max_value=20.0, value=1.0, step=0.1)
petal_width = st.number_input("petal_width", min_value=0.0, max_value=20.0, value=1.0, step=0.1)

# Prediction button
if st.button("Predict"):
    # Send data to FastAPI
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        params={
            "sepal_length": sepal_length,
            "sepal_width": sepal_width,
            "petal_length": petal_length,
            "petal_width": petal_width,
        },
        timeout=10,
    )

    if response.status_code == 200:
        st.write(response.json()["prediction"])
    else:
        st.error(f"Prediction failed ({response.status_code}): {response.text}")