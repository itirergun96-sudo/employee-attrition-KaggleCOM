import os
import streamlit as st
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")
model = joblib.load(model_path)

st.title("Employee Attrition Predictor 👩‍💼")
st.write("Enter employee information to estimate attrition risk.")

Age = st.number_input("Age", 18, 65, 30)
DailyRate = st.number_input("Daily Rate", 100, 2000, 800)
DistanceFromHome = st.number_input("Distance From Home", 1, 50, 10)
MonthlyIncome = st.number_input("Monthly Income", 1000, 20000, 5000)
TotalWorkingYears = st.number_input("Total Working Years", 0, 40, 5)
YearsAtCompany = st.number_input("Years At Company", 0, 40, 3)

BusinessTravel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
Department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
Gender = st.selectbox("Gender", ["Male", "Female"])
OverTime = st.selectbox("OverTime", ["Yes", "No"])

input_data = pd.DataFrame([{
    "Age": Age,
    "DailyRate": DailyRate,
    "DistanceFromHome": DistanceFromHome,
    "MonthlyIncome": MonthlyIncome,
    "TotalWorkingYears": TotalWorkingYears,
    "YearsAtCompany": YearsAtCompany,
    "BusinessTravel": BusinessTravel,
    "Department": Department,
    "Gender": Gender,
    "OverTime": OverTime
}])

input_data = pd.get_dummies(input_data)

if st.button("Predict Attrition"):
    prediction = model.predict(input_data)[0]
    result = "High Attrition Risk ⚠️" if prediction == 1 else "Low Attrition Risk ✅"
    st.success(result)

