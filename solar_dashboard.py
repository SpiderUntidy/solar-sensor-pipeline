import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from utils.pipelines import clean_sensor_pipeline
from utils.solvers import fit_panel_curve, solar_power_model, calculate_fit_metrics

st.title("Solar Panel Performance Analysis")

# Safely reference our data relative to the project root
DATA_PATH = "data/solar_raw_logs.csv"

try:
    # Load and clean the data using our pipeline
    df = clean_sensor_pipeline(DATA_PATH)
    st.sidebar.success("Data loaded and cleaned successfully.")

    # Interactive sliders for model parameters
    st.sidebar.header("Model Parameters")
    a_slider = st.sidebar.slider(
        "Max power saturation (a)", min_value=100.0, max_value=500.0, value=300.0
    )
    b_slider = st.sidebar.slider(
        "Scaling Efficiency (b)",
        min_value=0.001,
        max_value=0.01,
        value=0.003,
        step=0.001,
    )

    # Fit optimal curve
    popt = fit_panel_curve(df)
    a_opt, b_opt = popt[0], popt[1]

    # Generate dynamic curves
    I_range = np.linspace(0, df["irradiance"].max(), 100)
    P_manual = solar_power_model(I_range, a_slider, b_slider)
    P_optimal = solar_power_model(I_range, a_opt, b_opt)

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.scatter(
        df["irradiance"],
        df["power_output"],
        alpha=0.3,
        label="Data Points",
        color="grey",
    )
    ax.plot(I_range, P_manual, "--", label="Manual Fit", color="red")
    ax.plot(
        I_range,
        P_optimal,
        label="Optimal Fit (R²={:.3f})".format(
            calculate_fit_metrics(
                df["power_output"], solar_power_model(df["irradiance"], a_opt, b_opt)
            )[0]
        ),
        color="green",
    )
    ax.set_xlabel("Irradiance (W/m²)")
    ax.set_ylabel("Power Output (W)")
    ax.legend()
    st.pyplot(fig)

except FileNotFoundError:
    st.error(
        f"Could not find dataset at '{DATA_PATH}'. Did you forget to download the data or set the correct path?"
    )
