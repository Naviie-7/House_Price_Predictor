
from pathlib import Path
import pickle
import numpy as np
import streamlit as st

with open(Path(__file__).parent / "model.pkl", "rb") as f:
    m = pickle.load(f)

st.title("🏠 House Price Predictor")
st.write("Estimates sale prices for homes in Ames, Iowa (2006–2010 data).")

area = st.slider("Above-ground living area (sq ft)", 300, 5000, 1500)
basement = st.slider("Basement area (sq ft)", 0, 3000, 900)
quality = st.slider("Overall quality (1-10)", 1, 10, 5)
year = st.slider("Year built", 1872, 2010, 2000)
cars = st.slider("Garage capacity (cars)", 0, 4, 2)

if st.button("Predict Price", type="primary", width="stretch"):
    x = m["train_medians"].copy()
    inputs = {"GrLivArea": area, "TotalBsmtSF": basement,
              "TotalSF": area + basement, "OverallQual": quality,
              "YearBuilt": year, "HouseAge": max(2008 - year, 0),
              "GarageCars": cars}
    for name, value in inputs.items():
        if name in m["log_cols"]:
            value = np.log1p(value)
        x[m["feature_names"].index(name)] = value

    price = np.expm1(np.r_[1, x] @ m["coefficients"])
    st.metric("Estimated sale price", f"${price:,.0f}")
    st.caption("Model: Ridge Regression | Dataset: Ames Housing")
