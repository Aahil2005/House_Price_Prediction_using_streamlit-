import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

# --- Data Generation and Model Training Function ---
def train_and_save_model():
    print("Generating data and training model...")
    # Set random seed for reproducibility
    np.random.seed(42)

    # Generate 100 rows of data
    n_samples = 100
    data_dict = {
        'Area': np.random.randint(500, 3000, n_samples),
        'Bedrooms': np.random.randint(1, 6, n_samples),
        'Bathrooms': np.random.randint(1, 4, n_samples),
        'Age': np.random.randint(0, 30, n_samples)
    }

    # Create a base price and add some noise
    df = pd.DataFrame(data_dict)
    df['Price'] = (df['Area'] * 0.05) + \
                  (df['Bedrooms'] * 5) + \
                  (df['Bathrooms'] * 3) - \
                  (df['Age'] * 0.5) + \
                  np.random.normal(0, 2, n_samples)

    # Save to CSV (this will be used by the app)
    df.to_csv("house_data.csv", index=False)
    print("Dataset 'house_data.csv' created.")

    # Prepare data for training
    X = df[["Area","Bedrooms","Bathrooms","Age"]]
    y = df["Price"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train the Linear Regression model
    model = LinearRegression()
    model.fit(X_train,y_train)

    # Save the trained model to a file
    joblib.dump(model, 'model.pkl')
    print("Model trained and saved as 'model.pkl'.")

# --- Streamlit Application Logic ---
st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title("🏡 House Price Prediction App")
st.write("Enter the features of the house to get a predicted price.")

# Check if the model exists, if not, train and save it.
# This ensures the app can be run standalone and will train the model once.
if not os.path.exists('model.pkl'):
    train_and_save_model()

# Load the trained model
try:
    model = joblib.load('model.pkl')
except FileNotFoundError:
    st.error("Model file 'model.pkl' not found. Please ensure the model is trained and saved.")
    st.stop() # Stop the app if model is not found

# User input features
st.sidebar.header("Input House Details")

area = st.sidebar.number_input("Area (sq ft)", min_value=500, max_value=3000, value=1500)
bedrooms = st.sidebar.slider("Number of Bedrooms", min_value=1, max_value=6, value=3)
bathrooms = st.sidebar.slider("Number of Bathrooms", min_value=1, max_value=4, value=2)
age = st.sidebar.slider("Age of House (years)", min_value=0, max_value=30, value=10)

# Prediction button
if st.button("Predict House Price"):
    input_data = pd.DataFrame([[area, bedrooms, bathrooms, age]],
                              columns=["Area", "Bedrooms", "Bathrooms", "Age"])
    prediction = model.predict(input_data)[0]

    st.subheader("Predicted Price:")
    st.success(f"${prediction:,.2f}")
    st.write("*(Note: This is a simplified model and prediction is an estimate.)*")

st.markdown("---")
st.write("This app uses a simple Linear Regression model trained on synthetic data.")
