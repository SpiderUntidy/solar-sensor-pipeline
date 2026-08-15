import numpy as np
from scipy.optimize import curve_fit


def solar_power_model(I, a, b):
    """
    A simple model for solar power output based on irradiance.
    """
    return a * (1.0 - np.exp(-b * I))


def fit_panel_curve(cleaned_df, model=solar_power_model):
    """
    Fit a model to the cleaned data using non-linear least squares.
    """
    # Extract our cleaned x and y variables as NumPy arrays
    x_data = cleaned_df["irradiance"].to_numpy()
    y_data = cleaned_df["power_output"].to_numpy()

    # Estimate optimal parameters [a, b] with safe initial guess p0
    popt, pcov = curve_fit(model, x_data, y_data, p0=[350.0, 0.003])

    return popt


def calculate_fit_metrics(y_actual, y_predicted):
    """
    Calculate R-squared and residuals for model evaluation.
    """

    residuals = y_actual - y_predicted
    mean_actual = np.mean(y_actual)

    # Calculate the sum of squares for residuals and total
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y_actual - mean_actual) ** 2)

    if ss_tot == 0:
        raise ValueError("Total sum of squares is zero; cannot compute R-squared.")

    # Calculate R-squared
    r_squared = 1.0 - (ss_res / ss_tot)

    return r_squared, residuals
