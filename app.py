
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(page_title="HousePredict", page_icon="🏠")

st.title("🏠 HousePredict")
st.write("Estimate median house values using Linear Regression.")
st.caption("Based on historical California housing data from 1990.")

# Load the model trained in train_model.py
model_path = Path(__file__).parent / "models" / "linear_regression.joblib"

if not model_path.exists():
    st.error("Model not found. Run train_model.py first.")
    st.stop()

model = joblib.load(model_path)

st.subheader("Enter Housing Details")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Median Income ($10,000 units)", min_value=0.1, value=3.5
        )
        age = st.number_input(
            "Median House Age (years)", min_value=1.0, value=25.0
        )
        rooms = st.number_input(
            "Average Rooms per Household", min_value=1.0, value=5.0
        )
        bedrooms = st.number_input(
            "Average Bedrooms per Household", min_value=0.1, value=1.0
        )

    with col2:
        population = st.number_input(
            "Population", min_value=1.0, value=1500.0
        )
        occupancy = st.number_input(
            "Average People per Household", min_value=0.1, value=3.0
        )
        latitude = st.number_input(
            "Latitude", min_value=32.0, max_value=42.0, value=34.05
        )
        longitude = st.number_input(
            "Longitude", min_value=-125.0, max_value=-114.0, value=-118.25
        )

    submit = st.form_submit_button("Predict House Value")

if submit:
    data = pd.DataFrame([{
        "MedInc": income,
        "HouseAge": age,
        "AveRooms": rooms,
        "AveBedrms": bedrooms,
        "Population": population,
        "AveOccup": occupancy,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    prediction = model.predict(data)[0] * 100000

    if prediction < 0:
        st.warning(
            "The model returned a negative estimate. "
            "This input may be outside its reliable range."
        )
    else:
        st.success(f"Estimated Median House Value: ${prediction:,.2f}")

st.divider()

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", "$53,320")
col2.metric("RMSE", "$74,558")
col3.metric("R² Score", "0.5758")

st.caption(
    "These metrics are from the held-out test set. "
    "Predictions are educational estimates, not current market valuations."
)

st.subheader("Evaluation Charts")

plot_dir = Path(__file__).parent / "plots"

residual_plot = plot_dir / "residual_plot.png"
comparison_plot = plot_dir / "actual_vs_predicted.png"

if residual_plot.exists():
    st.image(str(residual_plot), caption="Residual Plot")

if comparison_plot.exists():
    st.image(str(comparison_plot), caption="Actual vs Predicted Values")
