import streamlit as st
import numpy as np
import pandas as pd
import pickle



with open("knn_model.pkl","rb")as f:
    model = pickle.load(f)



st.title("🏠 California House Price Prediction")

st.write("Enter the house features below to predict the median house value:")

# Input fields for each feature
longitude = st.number_input("Longitude", value=-118.0)
latitude = st.number_input("Latitude", value=34.0)
housing_median_age = st.number_input("Housing Median Age", min_value=1, max_value=100, value=20)
total_rooms = st.number_input("Total Rooms", min_value=1, value=2000)
total_bedrooms = st.number_input("Total Bedrooms", min_value=1, value=500)
population = st.number_input("Population", min_value=1, value=800)
households = st.number_input("Households", min_value=1, value=300)
median_income = st.number_input("Median Income", min_value=0.0, value=3.5)

# Prepare input data (order must match training data)
input_data = np.array([[longitude, latitude, housing_median_age,
                        total_rooms, total_bedrooms, population,
                        households, median_income]])

# Prediction button
if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"Estimated Median House Value: ${prediction[0]:,.2f}")

