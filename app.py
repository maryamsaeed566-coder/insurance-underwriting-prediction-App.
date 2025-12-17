import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt  # <-- Add this line

st.title("Insurance Data Analysis & Linear Regression App")
df = pd.read_csv(
    r"C:\Users\Administrator\Desktop\Insurance\insurance kaggle.csv"
)

st.subheader("Dataset Preview")
st.dataframe(df.head())
st.subheader("Age Distribution")

fig, ax = plt.subplots()
sns.histplot(df["age"], kde=True, ax=ax)
st.pyplot(fig)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Log transform
df["charges_log"] = np.log1p(df["charges"])

X = pd.get_dummies(
    df[["age", "sex", "bmi", "children", "smoker", "region"]],
    drop_first=True
)
y = df["charges_log"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

st.subheader("Model Performance")
st.write("R² Score:", r2_score(y_test, y_pred))
st.subheader("Predict Insurance Charges")

age = st.slider("Age", 18, 64, 30)
bmi = st.slider("BMI", 15.0, 45.0, 25.0)
children = st.slider("Children", 0, 5, 0)
sex = st.selectbox("Sex", ["male", "female"])
smoker = st.selectbox("Smoker", ["yes", "no"])
region = st.selectbox(
    "Region", ["southeast", "southwest", "northeast", "northwest"]
)

input_data = {
    "age": age,
    "bmi": bmi,
    "children": children,
    "sex_male": 1 if sex == "male" else 0,
    "smoker_yes": 1 if smoker == "yes" else 0,
    "region_northwest": 1 if region == "northwest" else 0,
    "region_southeast": 1 if region == "southeast" else 0,
    "region_southwest": 1 if region == "southwest" else 0,
}

input_df = pd.DataFrame([input_data]).reindex(columns=X.columns, fill_value=0)

if st.button("Predict"):
    log_pred = model.predict(input_df)[0]
    charges = np.expm1(log_pred)
    st.success(f"Estimated Charges: ${charges:,.2f}")
