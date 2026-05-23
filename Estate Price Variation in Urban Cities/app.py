import streamlit as st
import pandas as pd
import numpy as np
import joblib


model = joblib.load("model.pkl")
columns = joblib.load("columns.pkl")

st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title(" House Price Prediction App")
st.write("Enter details below to predict house price")



overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
gr_liv_area = st.number_input("Living Area (sq ft)", 500, 5000, 1500)
garage_cars = st.number_input("Garage Capacity (cars)", 0, 5, 1)
total_bsmt_sf = st.number_input("Basement Area (sq ft)", 0, 3000, 800)
full_bath = st.number_input("Full Bathrooms", 0, 5, 2)
year_built = st.number_input("Year Built", 1900, 2025, 2000)


input_dict = {
    "OverallQual": overall_qual,
    "GrLivArea": gr_liv_area,
    "GarageCars": garage_cars,
    "TotalBsmtSF": total_bsmt_sf,
    "FullBath": full_bath,
    "YearBuilt": year_built
}

input_df = pd.DataFrame([input_dict])


final_df = pd.DataFrame(columns=columns)

for col in input_df.columns:
    if col in final_df.columns:
        final_df.loc[0, col] = input_df[col][0]

final_df = final_df.fillna(0)


if st.button("Predict Price "):
    prediction = model.predict(final_df)
    st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")