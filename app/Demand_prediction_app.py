#!/usr/bin/env python
# coding: utf-8

# In[23]:


get_ipython().run_cell_magic('writefile', 'app.py', '\nimport streamlit as st\nimport pandas as pd\nimport numpy as np\nimport pickle\n\n@st.cache_resource\ndef load_artifacts():\n    with open("xgboost_demand_model.pkl", "rb") as f:\n        model = pickle.load(f)\n\n    with open("label_encoders.pkl", "rb") as f:\n        encoders = pickle.load(f)\n\n    return model, encoders\n\nmodel, encoders = load_artifacts()  \n\n\nst.title("Demand Forecasting App")\n\nst.divider()\n\nst.header("Input Features")\n\nprice = st.number_input("Price", min_value = 0.0, value = 50.0)\ndiscount = st.number_input("Discount (%)", min_value = 0, max_value = 100, value = 10)\nInventory_level = st.number_input("Inventory level", min_value = 0, value = 100)\nPromotion = st.selectbox("Promotion", [0,1])\ncompetitor_pricing = st.number_input("Competitor Price", min_value = 0.0, value=50.0)\n\n\ncategory = st.selectbox(\n    "Category",\n     encoders["Category"].classes_.tolist()\n)\n\ninput_data = pd.DataFrame({\n    "Price": [price],\n    "Discount" : [discount],\n    "Inventory Level": [Inventory_level],\n    "Promotion": [Promotion],\n    "Competitor Pricing" : [competitor_pricing],\n    "Category" : [category]\n\n}\n\n)\n\n\nfor col, encoder in encoders.items():\n    if col in input_data.columns:\n        input_data[col] = encoder.transform(input_data[col])\n\nst.divider()\n\nif st.button("Predict Demand"):\n\n    prediction = model.predict(input_data)[0]\n    st.success(f"Predicted Demand: {int(prediction)} Units")\n')

