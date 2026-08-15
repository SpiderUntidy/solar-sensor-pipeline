import streamlit as st
import matplotlib.pyplot as plt

import pandas as pd
import numpy as np

from scipy.optimize import curve_fit


def clean_sensor_pipeline(file_path):
    """
    Loads a raw solar sensor CSV, cleans data types, flags negative anomalies,
    and uses linear interpolation to fill gaps in irradiance.
    """
    try:
        # Load CSV defensively
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Target file not found at: {file_path}")

    # Ensure required columns exist
    required_cols = ["timestamp", "irradiance"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Clean and parse types
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["irradiance"] = pd.to_numeric(df["irradiance"], errors="coerce")

    # Drop rows without a valid timestamp
    df = df.dropna(subset=["timestamp"])

    # Replace physical impossibilities (negative sunlight) with NaN
    df.loc[df["irradiance"] < 0.0, "irradiance"] = np.nan

    # Interpolate missing irradiance values linearly to keep physics smooth
    df["irradiance"] = df["irradiance"].interpolate(method="linear")

    return df


def solar_power_model(I, a, b):
    """
    A simple model for solar power output based on irradiance.
    """
    return a * (1.0 - np.exp(-b * I))


def fit_panel_curve(cleaned_df):
    # Extract our cleaned x and y variables as NumPy arrays
    x_data = cleaned_df["irradiance"].to_numpy()
    y_data = cleaned_df["power_output"].to_numpy()

    # Run curve_fit to find optimal parameters [a, b]
    # popt contains the optimal values for a and b
    # pcov is the covariance matrix (representing parameter uncertainties)
    popt, pcov = curve_fit(solar_power_model, x_data, y_data, p0=[300.0, 0.002])

    return popt


def calculate_fit_metrics(y_actual, y_predicted):
    """
    Calculate R-squared and residuals for model evaluation.
    """
    # 1. Calculate residuals
    residuals = y_actual - y_predicted

    # 2. Calculate sum of squared residuals
    ss_res = np.sum(residuals**2)

    # 3. Calculate total sum of squares
    mean_actual = np.mean(y_actual)
    ss_tot = np.sum((y_actual - mean_actual) ** 2)

    # 4. Calculate R-squared
    r_squared = 1.0 - (ss_res / ss_tot)

    return r_squared, residuals


# Add interactive sliders to sidebar
a_val = st.slider("Max Power (a)", 100.0, 500.0, 300.0)
b_val = st.slider("Scaling (b)", 0.001, 0.01, 0.002, step=0.001)

# Compute the model curve
I_range = np.linspace(0, 1000, 200)
P_predicted = solar_power_model(I_range, a_val, b_val)

# Create standard Matplotlib figure
fig, ax = plt.subplots()
ax.plot(I_range, P_predicted, label="Fitted Curve", color="orange")
ax.set_xlabel("Irradiance (W/m²)")
ax.set_ylabel("Power Output (W)")
ax.legend()

# Render figure dynamically in the app
st.pyplot(fig)
