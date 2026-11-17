
import streamlit as st
import requests

st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="wide"
)

st.title("🍷 Wine Quality Prediction")
st.write("Enter the chemical properties of wine to predict its quality.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", value=7.4, min_value=0.0)
    volatile_acidity = st.number_input("Volatile Acidity", value=0.7, min_value=0.0)
    citric_acid = st.number_input("Citric Acid", value=0.0, min_value=0.0)
    residual_sugar = st.number_input("Residual Sugar", value=1.9, min_value=0.0)
    sulphates = st.number_input("Sulphates", value=0.56, min_value=0.0)
    alcohol = st.number_input("Alcohol", value=9.4, min_value=0.0)

with col2:
    chlorides = st.number_input("Chlorides", value=0.076, min_value=0.0)
    free_sulfur_dioxide = st.number_input(
        "Free Sulfur Dioxide", value=11.0, min_value=0.0
    )
    total_sulfur_dioxide = st.number_input(
        "Total Sulfur Dioxide", value=34.0, min_value=0.0
    )
    density = st.number_input(
        "Density", value=0.9978, min_value=0.0, format="%.5f"
    )
    ph = st.number_input("pH", value=3.51, min_value=0.0)

st.divider()

if st.button("Predict Wine Quality", use_container_width=True):

    input_data = {
        "fixed_acidity": fixed_acidity,
        "volatile_acidity": volatile_acidity,
        "citric_acid": citric_acid,
        "residual_sugar": residual_sugar,
        "sulphates": sulphates,
        "alcohol": alcohol,
        "chlorides": chlorides,
        "free_sulfur_dioxide": free_sulfur_dioxide,
        "total_sulfur_dioxide": total_sulfur_dioxide,
        "density": density,
        "pH": ph
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=input_data,
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Wine Quality: {result['prediction']}"
            )

        else:
            st.error(response.text)

    except requests.exceptions.ConnectionError:
        st.error("Please start the FastAPI server first.")

    except requests.exceptions.Timeout:
        st.error("Server took too long to respond.")

st.caption("Educational ML prediction only.")
