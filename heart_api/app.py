import requests
import streamlit as st


# ---------- Page configuration ----------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
)

st.title("❤️ Heart Disease Prediction")
st.write("Enter the patient details below.")

st.info(
    "This application uses a Bagging Classifier. "
    "Enter categorical values using the encodings expected by your training dataset."
)


st.subheader("Patient Information")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=45, step=1)
    sex = st.selectbox("Sex (dataset encoding)", options=[0, 1],
                       format_func=lambda x: f"{x}")
    cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3])
    trestbps = st.number_input(
        "Resting Blood Pressure (trestbps)",
        min_value=50.0, max_value=250.0, value=120.0, step=1.0
    )
    chol = st.number_input(
        "Serum Cholesterol (chol)",
        min_value=0.0, max_value=700.0, value=200.0, step=1.0
    )

with col2:
    fbs = st.selectbox("Fasting Blood Sugar (fbs)", options=[0, 1])
    restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2])
    thalach = st.number_input(
        "Maximum Heart Rate (thalach)",
        min_value=40.0, max_value=250.0, value=150.0, step=1.0
    )
    exang = st.selectbox("Exercise-Induced Angina (exang)", options=[0, 1])


with col3:
    oldpeak = st.number_input(
        "ST Depression (oldpeak)",
        min_value=0.0, max_value=10.0, value=1.0, step=0.1
    )
    slope = st.selectbox("Slope", options=[0, 1, 2])
    ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3])

st.caption(
    "Categorical fields use numeric dataset encodings, not descriptive medical categories. "
    "Confirm the mapping against the dataset used to train the model."
)

st.divider()

if st.button("Predict", use_container_width=True, type="primary"):
    input_data = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=input_data,
            timeout=15,
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Result")
            if result["outcome"] == 1:
                st.error("⚠️ Heart Disease Detected")
            else:
                st.success("✅ No Heart Disease Detected")

            if "heart_disease_probability" in result:
                st.metric(
                    "Model-estimated heart disease probability",
                    f'{result["heart_disease_probability"] * 100:.2f}%'
                )
                st.metric(
                    "Model-estimated no heart disease probability",
                    f'{result["no_heart_disease_probability"] * 100:.2f}%'
                )

        elif response.status_code == 422:
            st.error("Please check the input values.")
            for error in response.json().get("detail", []):
                st.write(error.get("msg", "Invalid input"))

        elif response.status_code == 503:
            st.error("The prediction model is unavailable. Check the FastAPI backend.")

        else:
            st.error(f"Server error: {response.status_code}")
            st.write(response.text)

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to FastAPI. Start the backend first.")

    except requests.exceptions.Timeout:
        st.error("The request timed out. Please try again.")

    except requests.exceptions.RequestException as e:
        st.error(f"API request failed: {e}")

