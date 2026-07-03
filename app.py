
import streamlit as st
import numpy as np
import pickle

with open("model.pkl", "rb") as f:
    model_data=pickle.load(f)

coefficients=model_data["coefficients"]
feature_names=model_data["feature_names"]
train_medians = model_data["train_medians"]

st.title("🏠 House Price Predictor")
st.write("Fill in the details below to get an estimated sale price.")

gr_liv_area=st.slider("Above Ground Living Area (sq ft)", 300, 5000, 1500)
overall_qual=st.slider("Overall Quality (1-10)", 1, 10, 5)
year_built=st.slider("Year Built", 1870, 2026, 2000)
garage_cars=st.slider("Garage Capacity (cars)", 0, 4, 2)
total_sf=st.slider("Total square footage", 500, 8000, 2000)

if st.button("Predict Price", type="primary", use_container_width=True):
    input_values = train_medians.copy()

    input_values[feature_names.index("GrLivArea")]   = gr_liv_area
    input_values[feature_names.index("OverallQual")] = overall_qual
    input_values[feature_names.index("YearBuilt")]   = year_built
    input_values[feature_names.index("GarageCars")]  = garage_cars
    input_values[feature_names.index("TotalSF")]     = total_sf

    input_with_bias=np.r_[1, input_values]

    log_price=np.dot(input_with_bias, coefficients)
    price=log_price

    st.markdown(
        f"""
        <div style='text-align: center; padding: 30px; background-color: #1e1e2e;
        border-radius: 12px; margin-top: 20px;'>
            <p style='color: gray; font-size: 16px;'>Estimated Sale Price</p>
            <h1 style='color: #ff4b4b; font-size: 56px;'>${price:,.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("Model: Linear Regression | Dataset: Ames Housing")
