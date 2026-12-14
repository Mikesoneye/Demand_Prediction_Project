#!/usr/bin/env python
# coding: utf-8
import streamlit as st
import pandas as pd
import numpy as np
import pickle

@st.cache_resource
def load_artifacts():
    with open("xgboost_demand_model.pkl", "rb") as f:
        model = pickle.load(f)
    
    with open("label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)

    return model, encoders

model, encoders = load_artifacts()  


st.title("Demand Forecasting App")

st.divider()

st.header("Input Features")

price = st.number_input("Price", min_value = 0.0, value = 50.0)
discount = st.number_input("Discount (%)", min_value = 0, max_value = 100, value = 10)
Inventory_level = st.number_input("Inventory level", min_value = 0, value = 100)
Promotion = st.selectbox("Promotion", [0,1])
competitor_pricing = st.number_input("Competitor Price", min_value = 0.0, value=50.0)


category = st.selectbox(
    "Category",
     encoders["Category"].classes_.tolist()
)

input_data = pd.DataFrame({
    "Price": [price],
    "Discount" : [discount],
    "Inventory Level": [Inventory_level],
    "Promotion": [Promotion],
    "Competitor Pricing" : [competitor_pricing],
    "Category" : [category]

}
   
)


for col, encoder in encoders.items():
    if col in input_data.columns:
        input_data[col] = encoder.transform(input_data[col])

st.divider()

if st.button("Predict Demand"):

    prediction = model.predict(input_data)[0]
    st.success(f"Predicted Demand: {int(prediction)} Units")
