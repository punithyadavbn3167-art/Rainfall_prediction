"""
Automated Test Suite for AI/ML Rainfall & Flood Inundation Prediction System
============================================================================
File: tests/test_pipeline.py

Tests:
1. Data files integrity and shape
2. Model serialization bundles
3. Rainfall prediction inference (Model 1)
4. Flood risk classification inference (Model 2)
5. Integrated end-to-end pipeline
6. Database logging and retrieval (SQLite)
7. Multi-station map predictions
"""

import unittest
import os
import pandas as pd
import joblib

from src.config import (
    WEATHER_DATA_PATH,
    FLOOD_DATA_PATH,
    RAINFALL_MODEL_PATH,
    FLOOD_MODEL_PATH,
    PREPROCESSORS_PATH,
    MONITORING_STATIONS
)
from src.rainfall_model import predict_rainfall
from src.flood_model import predict_flood_risk
from src.prediction import run_integrated_prediction, predict_all_monitoring_stations
from src.database import get_recent_predictions, get_all_stations, insert_prediction


class TestRainfallFloodMVP(unittest.TestCase):

    def test_01_datasets_exist_and_valid(self):
        """Verify that both datasets exist, are non-empty, and contain required columns."""
        self.assertTrue(WEATHER_DATA_PATH.exists(), f"Missing: {WEATHER_DATA_PATH}")
        self.assertTrue(FLOOD_DATA_PATH.exists(), f"Missing: {FLOOD_DATA_PATH}")

        df_weather = pd.read_csv(str(WEATHER_DATA_PATH))
        df_flood = pd.read_csv(str(FLOOD_DATA_PATH))

        self.assertGreater(len(df_weather), 500, "Weather dataset too small.")
        self.assertGreater(len(df_flood), 500, "Flood dataset too small.")

        # Check required columns
        for col in ["Temperature_C", "Humidity_pct", "Rainfall_mm", "Heavy_Rainfall"]:
            self.assertIn(col, df_weather.columns)

        for col in ["Rainfall_mm", "Elevation_m", "Slope_deg", "Risk_Level"]:
            self.assertIn(col, df_flood.columns)

    def test_02_model_artifacts_loadable(self):
        """Ensure all trained models and scalers load cleanly."""
        self.assertTrue(RAINFALL_MODEL_PATH.exists(), "Rainfall model artifact missing.")
        self.assertTrue(FLOOD_MODEL_PATH.exists(), "Flood model artifact missing.")
        self.assertTrue(PREPROCESSORS_PATH.exists(), "Preprocessors artifact missing.")

        bundle_rain = joblib.load(str(RAINFALL_MODEL_PATH))
        bundle_flood = joblib.load(str(FLOOD_MODEL_PATH))

        self.assertIn("regressor", bundle_rain)
        self.assertIn("classifier", bundle_rain)
        self.assertIn("model", bundle_flood)

    def test_03_rainfall_model_inference(self):
        """Test Model 1 under monsoon depression vs fair weather conditions."""
        # Monsoon conditions
        res_storm = predict_rainfall(
            temperature_c=24.0,
            humidity_pct=95.0,
            pressure_hpa=995.0,
            wind_speed_kmh=35.0,
            cloud_cover_pct=95.0
        )
        self.assertGreater(res_storm["predicted_rainfall_mm"], 25.0)

        # Clear sunny conditions
        res_fair = predict_rainfall(
            temperature_c=32.0,
            humidity_pct=45.0,
            pressure_hpa=1014.0,
            wind_speed_kmh=8.0,
            cloud_cover_pct=15.0
        )
        self.assertLess(res_fair["predicted_rainfall_mm"], 15.0)

    def test_04_flood_risk_inference(self):
        """Test Model 2 risk classification logic."""
        # High Risk Scenario: valley basin, flat slope, high rainfall, past flood
        res_high = predict_flood_risk(
            rainfall_mm=95.0,
            temperature_c=24.0,
            humidity_pct=92.0,
            elevation_m=880.0,
            slope_deg=1.0,
            historical_flood=1
        )
        self.assertEqual(res_high["predicted_risk_level"], "High")

        # Low Risk Scenario: elevated ridge, steep slope, light shower, no flood history
        res_low = predict_flood_risk(
            rainfall_mm=5.0,
            temperature_c=30.0,
            humidity_pct=50.0,
            elevation_m=945.0,
            slope_deg=5.2,
            historical_flood=0
        )
        self.assertEqual(res_low["predicted_risk_level"], "Low")

    def test_05_integrated_pipeline_and_db(self):
        """Test end-to-end integrated prediction and SQLite persistence."""
        location = {
            "name": "Unit Test Station",
            "latitude": 12.9500,
            "longitude": 77.6000,
            "elevation_m": 890.0,
            "slope_deg": 1.5,
            "historical_flood": 1
        }
        weather = {
            "temperature_c": 25.0,
            "humidity_pct": 92.0,
            "pressure_hpa": 998.0,
            "wind_speed_kmh": 26.0,
            "cloud_cover_pct": 90.0
        }

        output = run_integrated_prediction(location, weather, save_to_db=True)
        self.assertIn("predicted_rainfall_mm", output)
        self.assertIn("flood_risk_level", output)
        self.assertIn("advisory", output)
        self.assertIsNotNone(output.get("db_record_id"))

        # Verify record exists in SQLite
        history_df = get_recent_predictions(limit=10)
        self.assertFalse(history_df.empty)
        self.assertIn("Unit Test Station", history_df["Location"].values)

    def test_06_multi_station_batch_predictions(self):
        """Verify bulk prediction for the interactive GIS Folium map."""
        weather = {
            "temperature_c": 26.0,
            "humidity_pct": 85.0,
            "pressure_hpa": 1002.0,
            "wind_speed_kmh": 20.0,
            "cloud_cover_pct": 80.0
        }
        batch = predict_all_monitoring_stations(weather)
        self.assertEqual(len(batch), len(MONITORING_STATIONS))
        for item in batch:
            self.assertIn(item["flood_risk_level"], ["Low", "Moderate", "High"])


if __name__ == "__main__":
    unittest.main()
