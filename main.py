
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("house_data.csv")

# Separate input and output
X = data[["Area", "Bedrooms", "Bathrooms", "Age"]]
y = data["Price"]

# Divide data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Display input and output
print("Input Features (X):")
print(X.head())

print("\nOutput (y):")
print(y.head())

print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

# Display training and testing data
print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Prices:", y_train.shape)
print("Testing Prices:", y_test.shape)


# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")


# Predict house prices
predictions = model.predict(X_test)

# Display predicted prices
print("\nPredicted House Prices:")

for price in predictions:
    print("₹", round(price, 2))

# Display actual prices
print("\nActual House Prices:")
print(y_test.values)

# Evaluate model performance
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\nModel Evaluation:")
print("R2 Score:", round(r2, 2))
print("Mean Absolute Error:", round(mae, 2))


# Take house details from the user
print("\nEnter House Details:")

area = float(input("Enter Area (sq ft): "))
bedrooms = int(input("Enter Bedrooms: "))
bathrooms = int(input("Enter Bathrooms: "))
age = int(input("Enter House Age: "))

# Make prediction
new_house = pd.DataFrame(
    [[area, bedrooms, bathrooms, age]],
    columns=["Area", "Bedrooms", "Bathrooms", "Age"]
)

predicted_price = model.predict(new_house)

print("\nPredicted House Price: ₹", round(predicted_price[0], 2))
