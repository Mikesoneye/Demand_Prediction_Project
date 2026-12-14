# Demand_Prediction_Project
## Live Demo
[Click here to access the Demand Forecasting App](https://demandpredictionproject-jccfn7evmfnjgjfjqggsne.streamlit.app/)
### An end-to-end machine learning project exploring demand prediction using Python, exploratory data analysis, XGBoost regression, model evaluation, and an interactive Streamlit application.
## Project Overview
### Retail demand prediction can support inventory planning, purchasing decisions, replenishment, and operational efficiency. This project analyzes a retail dataset containing 76,000 observations and develops machine-learning models to estimate demand using pricing, discounts, inventory, promotion, and product category information.
### The project also includes an interactive prediction application built with Streamlit.
## Business Objectives
- Explore demand patterns across product categories and promotions.
- Investigate relationships between demand and business variables.
- Develop a regression model for demand prediction.
- Evaluate predictive performance using appropriate metrics.
- Provide an interactive interface for generating predictions.
## Dataset
The dataset contains 76,000 observations and 16 columns, including:
`Date`, `Store ID`, `Product ID`, `Category`, `Region`, `Inventory Level`, `Units Sold`, `Units Ordered`, `Price`, `Discount`, `Weather Condition`, `Promotion`, `Competitor Pricing`, `Seasonality`, `Epidemic`, `Demand`.

## Tools & Technologies
Python, Pandas, Numpy, Seaborn, Scikit-learn, XGBoost, Streamlit, Jupyter Notebook
## Data Inspection and Quality Assessment
### The dataset was inspected using head(), sample(5), data types, descriptive statistics, and structural information. Data quality was assessed by checking missing values and duplicate records, while the distribution of the Epidemic variable was examined.

<img width="1069" height="667" alt="data quality" src="https://github.com/user-attachments/assets/303293ef-8b1e-4058-a16b-9351104c7048" />

## Exploratory Data Analysis (EDA)
### Features including year, month, day, and weekday were extracted from the date. Discounted price and sell-through rate were derived, followed by aggregation of demand across categories, regions, seasonality, and promotions. Visualizations including histograms, scatterplots, boxplots, barplots, and regression plots were used to explore demand patterns and relationships.

<img width="707" height="441" alt="EDA1" src="https://github.com/user-attachments/assets/bf8e113e-2cab-420e-a94d-eaf4ffd8b518" />

<img width="606" height="494" alt="v1" src="https://github.com/user-attachments/assets/9fd0c554-e23d-468c-81ac-5a23bcad69ce" />

<img width="654" height="497" alt="v2" src="https://github.com/user-attachments/assets/a0cf3bf6-fda0-4ab1-820d-a2986d69861d" />

<img width="694" height="547" alt="v3" src="https://github.com/user-attachments/assets/53bbd995-e7ab-43b9-bb78-ea9a7ed8932a" />

## Feature Preparation
### Six predictor variables—Price, Discount, Inventory Level, Promotion, Competitor Pricing, and Category—were selected to predict Demand. Categorical variables were transformed using LabelEncoder, and the dataset was divided into 80% training data and 20% testing data using train_test_split.

<img width="686" height="522" alt="feaure preparation" src="https://github.com/user-attachments/assets/b4d182e9-3718-4a3a-a676-eafacd322b88" />

## Regression Modelling with XGBoost
### An XGBRegressor was initialized with the reg:squarederror objective and parallel processing enabled (n_jobs=-1) to model demand as a continuous numerical variable.
## Hyperparameter Optimization
### RandomizedSearchCV evaluated 25 randomly selected hyperparameter combinations using 3-fold cross-validation, optimizing negative Mean Absolute Error. The search explored n_estimators values of 200, 300, and 500; maximum depths of 3, 4, 6, and 8; learning rates of 0.01, 0.05, and 0.1; and combinations of subsampling, column sampling, and minimum child weight to identify the best-performing configuration.
## Model Evaluation
### The optimized model generated predictions on the 20% held-out test set. Mean Squared Error (MSE) was calculated to quantify the average squared difference between actual and predicted demand values.


<img width="703" height="548" alt="3 in 1" src="https://github.com/user-attachments/assets/831c0f08-7af4-4ce6-a4db-9955756aab33" />

## Feature Importance Analysis
### The XGBoost model's feature importance scores were extracted for the six predictor variables, sorted in descending order, and visualized using a bar chart to identify the variables contributing most to demand predictions.


<img width="618" height="558" alt="feature importance" src="https://github.com/user-attachments/assets/c5bcf8a1-3d43-4aa4-b76f-e0a934ee5620" />

## Interactive Application Development
### The trained XGBoost model and fitted categorical label encoders were serialized into two Pickle files (`xgboost_demand_model.pkl` and `label_encoders.pkl`) for reuse in the prediction application, enabling model inference without retraining during each application session.

<img width="977" height="621" alt="app code 11" src="https://github.com/user-attachments/assets/30e4ff31-bad2-4998-b2ae-2084df70e3e8" />
<img width="985" height="385" alt="app code 22" src="https://github.com/user-attachments/assets/41151107-d9f7-4fa0-afe9-ea6213e6e226" />

<img width="851" height="700" alt="app" src="https://github.com/user-attachments/assets/dc0624c3-7ad5-4b66-9f19-593534fac99e" />



