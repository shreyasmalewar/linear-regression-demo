import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("Simple Linear Regression Visualizer")

# Generate synthetic data
st.sidebar.header("Data Settings")
n_points = st.sidebar.slider("Number of data points", 10, 200, 50)
noise = st.sidebar.slider("Noise level", 0.0, 10.0, 2.0)

np.random.seed(42)
X = 2 * np.random.rand(n_points, 1)
y = 4 + 3 * X + np.random.randn(n_points, 1) * noise

# Fit linear regression model
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

# Display coefficients
st.subheader("Model Parameters")
st.write(f"Slope (coef): {model.coef_[0][0]:.3f}")
st.write(f"Intercept: {model.intercept_[0]:.3f}")

# Plot
fig, ax = plt.subplots()
ax.scatter(X, y)
ax.plot(X, y_pred)
ax.set_xlabel("X")
ax.set_ylabel("y")
ax.set_title("Linear Regression Fit")

st.pyplot(fig)

# Optional: user input prediction
st.subheader("Make a Prediction")
user_x = st.number_input("Enter X value", value=1.0)
user_pred = model.predict([[user_x]])
st.write(f"Predicted y: {user_pred[0][0]:.3f}")