# predict_diabetes.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns

# Load model and scaler
model = load_model('C:\Python\ml_code\diabetes\diabetes_model.h5')
scaler = joblib.load('C:\Python\ml_code\diabetes\scaler.pkl')

# Load sample data for visualization
df = pd.read_csv('C:\Python\ml_code\diabetes\diabetes.csv')

st.set_page_config(page_title="AI Diabetes Risk Assessment", layout="centered")

st.title("🧠 AI Diabetes Risk Assessment")
st.write("Adjust the sliders below to assess your risk of diabetes.")

# Sidebar input
st.sidebar.header("Input Your Health Data")

glucose = st.sidebar.slider("Glucose Level", 0, 200, 100)
insulin = st.sidebar.slider("Insulin Level", 0, 846, 79)
bmi = st.sidebar.slider("BMI", 0.0, 67.1, 25.0)
age = st.sidebar.slider("Age", 10, 100, 30)

# User input array
user_data = np.array([[glucose, insulin, bmi, age]])

# Preprocess
# We need to pad the input to match original training shape (8 features)
X_full = np.zeros((1, 8))  # 8 features
X_full[0, 1] = glucose
X_full[0, 4] = insulin
X_full[0, 5] = bmi
X_full[0, 7] = age

X_scaled = scaler.transform(X_full)
prediction = model.predict(X_scaled)[0][0]

# Show prediction
st.subheader("🩺 Prediction")
if prediction >= 0.5:
    st.error(f"**High Risk of Diabetes** (Probability: {prediction:.2f})")
else:
    st.success(f"**Low Risk of Diabetes** (Probability: {prediction:.2f})")

# Show charts
st.subheader("📊 Data Visualizations")

# Correlation heatmap
st.markdown("**Feature Correlation Heatmap**")
fig, ax = plt.subplots()
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
st.pyplot(fig)

# Outcome distribution
st.markdown("**Diabetes Outcome Distribution**")
fig2, ax2 = plt.subplots()
sns.countplot(x='Outcome', data=df, ax=ax2)
st.pyplot(fig2)

# Age vs BMI scatter
st.markdown("**Age vs BMI by Diabetes Outcome**")
fig3, ax3 = plt.subplots()
sns.scatterplot(data=df, x='Age', y='BMI', hue='Outcome', ax=ax3)
st.pyplot(fig3)
