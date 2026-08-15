import pandas as pd
import numpy as np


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
    required_cols = ["timestamp", "irradiance", "power_output"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Clean and parse types
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["irradiance"] = pd.to_numeric(df["irradiance"], errors="coerce")
    df["power_output"] = pd.to_numeric(df["power_output"], errors="coerce")

    # Drop rows without a valid timestamp
    df = df.dropna(subset=["timestamp"])

    # Replace physical impossibilities (negative sunlight) with NaN
    df.loc[df["irradiance"] < 0.0, "irradiance"] = np.nan
    df.loc[df["power_output"] < 0.0, "power_output"] = np.nan

    # Interpolate missing values linearly to keep physics smooth
    df["irradiance"] = df["irradiance"].interpolate(method="linear")
    df["power_output"] = df["power_output"].interpolate(method="linear")

    return df
