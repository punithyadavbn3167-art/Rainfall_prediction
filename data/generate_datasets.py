"""
Dataset Generation Script for AI/ML Rainfall & Flood Inundation Prediction MVP
=============================================================================
This script generates two realistic, physically coherent datasets:
1. weather_rainfall_data.csv: Atmospheric features for rainfall prediction.
   Follows India Meteorological Department (IMD) criteria (Heavy rain >= 64.5 mm).
2. flood_risk_data.csv: Topographical & environmental features for flood risk classification.
   Uses a physics-grounded hydrological proxy score to classify Low, Moderate, High risk.
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)
DATA_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_rainfall_dataset(n_samples: int = 1500) -> str:
    """
    Generates a daily atmospheric dataset where rainfall is physically correlated
    with high humidity, low barometric pressure, high cloud cover, and moderate-to-high wind.
    """
    dates = pd.date_range(start="2022-01-01", periods=n_samples, freq="D")

    # Barometric pressure (hPa): Normal: ~1012, Monsoon Depressions: 994 - 1004
    pressure = np.random.normal(loc=1009, scale=5.5, size=n_samples)
    pressure = np.clip(pressure, 990, 1022)

    # Relative Humidity (%): High during monsoon depressions
    humidity_base = 65 + (1014 - pressure) * 2.2 + np.random.normal(0, 6, n_samples)
    humidity = np.clip(humidity_base, 35, 99)

    # Cloud cover (%): Heavily driven by humidity and low pressure
    cloud_base = 0.82 * humidity + (1012 - pressure) * 2.5 + np.random.normal(0, 5, n_samples)
    cloud_cover = np.clip(cloud_base, 5, 100)

    # Temperature (C): Cooler during heavy cloud cover / rainfall
    temp_base = 34 - (humidity / 100.0) * 8.0 - (cloud_cover / 100.0) * 5.0 + np.random.normal(0, 1.8, n_samples)
    temp = np.clip(temp_base, 19, 41)

    # Wind speed (km/h): Gusty during low pressure squalls
    wind_base = 12 + (1015 - pressure) * 1.1 + np.random.normal(0, 4, n_samples)
    wind_speed = np.clip(wind_base, 4, 60)

    # Physical Rainfall Formulation:
    # Strong moisture index combines high humidity (>70%), high cloud cover (>65%), and low pressure (<1008 hPa)
    moisture_index = (
        0.45 * (humidity / 100.0) +
        0.35 * (cloud_cover / 100.0) +
        0.20 * np.clip((1015 - pressure) / 20.0, 0, 1)
    )

    # Rain occurrence probability
    rain_prob = 1.0 / (1.0 + np.exp(-10 * (moisture_index - 0.62)))
    is_rain = np.random.binomial(1, rain_prob, size=n_samples)

    # Rainfall depth in mm
    # Exponential intensity scaled by moisture convergence
    rainfall_intensity = (
        np.exp(moisture_index * 4.2) * (humidity / 80.0) * (cloud_cover / 80.0)
    ) + np.random.normal(0, 3.5, n_samples)
    rainfall_intensity = np.clip(rainfall_intensity, 0.0, 195.0)

    rainfall_mm = np.where(is_rain == 1, rainfall_intensity, 0.0)
    rainfall_mm = np.round(rainfall_mm, 1)

    # IMD Threshold: Heavy rainfall is >= 64.5 mm
    heavy_rainfall = (rainfall_mm >= 64.5).astype(int)

    df_weather = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Temperature_C": np.round(temp, 1),
        "Humidity_pct": np.round(humidity, 1),
        "Atmospheric_Pressure_hPa": np.round(pressure, 1),
        "Wind_Speed_kmh": np.round(wind_speed, 1),
        "Cloud_Cover_pct": np.round(cloud_cover, 1),
        "Rainfall_mm": rainfall_mm,
        "Heavy_Rainfall": heavy_rainfall
    })

    file_path = os.path.join(DATA_DIR, "weather_rainfall_data.csv")
    df_weather.to_csv(file_path, index=False)
    return file_path


def generate_flood_risk_dataset(n_samples: int = 1500) -> str:
    """
    Generates topographical and environmental data across monitored urban/regional points.
    Uses physics-grounded rational runoff calculations.
    """
    locations = [
        {"name": "Silk Board Junction", "lat": 12.9176, "lon": 77.6238, "base_elev": 895, "base_slope": 1.2, "hist_flood": 1},
        {"name": "Bellandur Lake Catchment", "lat": 12.9365, "lon": 77.6728, "base_elev": 880, "base_slope": 1.0, "hist_flood": 1},
        {"name": "Kaggadasapura Valley", "lat": 12.9842, "lon": 77.6811, "base_elev": 890, "base_slope": 1.5, "hist_flood": 1},
        {"name": "Hebbal Low Basin", "lat": 13.0358, "lon": 77.5970, "base_elev": 905, "base_slope": 2.0, "hist_flood": 1},
        {"name": "HSR Sector 6 Depressions", "lat": 12.9116, "lon": 77.6389, "base_elev": 898, "base_slope": 1.4, "hist_flood": 1},
        {"name": "Indiranagar 100ft Area", "lat": 12.9719, "lon": 77.6412, "base_elev": 922, "base_slope": 3.8, "hist_flood": 0},
        {"name": "Whitefield IT Corridor", "lat": 12.9698, "lon": 77.7500, "base_elev": 915, "base_slope": 3.2, "hist_flood": 0},
        {"name": "Majestic Central Bus Terminus", "lat": 12.9767, "lon": 77.5713, "base_elev": 930, "base_slope": 4.1, "hist_flood": 0},
        {"name": "Electronic City Phase 1", "lat": 12.8452, "lon": 77.6602, "base_elev": 910, "base_slope": 2.8, "hist_flood": 0},
        {"name": "Yelahanka Old Town", "lat": 13.1007, "lon": 77.5963, "base_elev": 912, "base_slope": 2.2, "hist_flood": 1},
        {"name": "KR Puram Lake Inflow", "lat": 13.0075, "lon": 77.7031, "base_elev": 885, "base_slope": 1.1, "hist_flood": 1},
        {"name": "Sadashivanagar Ridge", "lat": 13.0068, "lon": 77.5813, "base_elev": 948, "base_slope": 5.5, "hist_flood": 0}
    ]

    rows = []
    for _ in range(n_samples):
        loc = np.random.choice(locations)

        temp = np.random.uniform(22.0, 36.0)
        humidity = np.random.uniform(45.0, 98.0)

        # Rainfall samples across ranges
        rainfall = np.random.choice([
            np.random.uniform(0.0, 20.0),    # Dry / very light
            np.random.uniform(20.0, 60.0),   # Moderate rain
            np.random.uniform(60.0, 140.0)   # Heavy rain
        ], p=[0.48, 0.32, 0.20])

        elevation = float(loc["base_elev"] + np.random.normal(0, 3.0))
        slope = float(np.clip(loc["base_slope"] + np.random.normal(0, 0.3), 0.5, 8.5))
        hist_flood = int(loc["hist_flood"])

        # Hydrological runoff index
        norm_rain = rainfall / 100.0
        norm_elev = (950.0 - elevation) / 75.0
        norm_slope = (6.0 - np.clip(slope, 0.5, 6.0)) / 5.5
        norm_hum = humidity / 100.0

        risk_score = (
            0.45 * norm_rain +
            0.20 * norm_elev +
            0.15 * norm_slope +
            0.10 * norm_hum +
            0.10 * hist_flood
        ) + np.random.normal(0, 0.02)

        if risk_score < 0.42:
            risk_label = "Low"
        elif risk_score < 0.70:
            risk_label = "Moderate"
        else:
            risk_label = "High"

        rows.append({
            "Location_Name": loc["name"],
            "Latitude": loc["lat"],
            "Longitude": loc["lon"],
            "Rainfall_mm": round(rainfall, 1),
            "Temperature_C": round(temp, 1),
            "Humidity_pct": round(humidity, 1),
            "Elevation_m": round(elevation, 1),
            "Slope_deg": round(slope, 2),
            "Historical_Flood": hist_flood,
            "Inundation_Risk_Score": round(float(np.clip(risk_score, 0.0, 1.0)), 3),
            "Risk_Level": risk_label
        })

    df_flood = pd.DataFrame(rows)
    file_path = os.path.join(DATA_DIR, "flood_risk_data.csv")
    df_flood.to_csv(file_path, index=False)
    return file_path


if __name__ == "__main__":
    p1 = generate_rainfall_dataset()
    p2 = generate_flood_risk_dataset()
    print("Regenerated coherent datasets successfully.")
