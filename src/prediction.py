"""
Unified Prediction Pipeline for Heavy Rainfall & Inundation System
==================================================================
File: src/prediction.py

Responsibilities:
1. Orchestrates the 2-Stage AI/ML inference:
   Stage 1: Atmospheric features -> Rainfall (mm) & Heavy Rain Probability (%)
   Stage 2: Rainfall + Topography -> Flood Inundation Risk Level (Low/Moderate/High)
2. Generates actionable Civic Early Warning Advisories.
3. Automatically persists queries and predictions into the SQLite database.
4. Generates batch predictions across all monitoring stations for map visualization.
"""

from typing import Dict, Any, List, Optional
import pandas as pd

from src.rainfall_model import predict_rainfall
from src.flood_model import predict_flood_risk
from src.utils import generate_early_warning_advisory, get_logger
from src.database import insert_prediction, get_all_stations

logger = get_logger("PredictionPipeline")


def run_integrated_prediction(
    location_data: Dict[str, Any],
    weather_data: Dict[str, Any],
    override_rainfall_mm: Optional[float] = None,
    save_to_db: bool = True
) -> Dict[str, Any]:
    """
    Executes the complete integrated early warning pipeline for a given location.
    
    Args:
        location_data: Dict containing 'name', 'latitude', 'longitude',
                       'elevation_m', 'slope_deg', 'historical_flood'.
        weather_data: Dict containing 'temperature_c', 'humidity_pct',
                      'pressure_hpa', 'wind_speed_kmh', 'cloud_cover_pct'.
        override_rainfall_mm: Optional manual rainfall value; if None, uses ML predicted rainfall.
        save_to_db: Whether to log this prediction into the SQLite database.

    Returns:
        Dict: Complete inference report including rainfall, risk level, probabilities, and advisory.
    """
    # -------------------------------------------------------------
    # Stage 1: AI/ML Rainfall Prediction
    # -------------------------------------------------------------
    rain_output = predict_rainfall(
        temperature_c=float(weather_data["temperature_c"]),
        humidity_pct=float(weather_data["humidity_pct"]),
        pressure_hpa=float(weather_data["pressure_hpa"]),
        wind_speed_kmh=float(weather_data["wind_speed_kmh"]),
        cloud_cover_pct=float(weather_data["cloud_cover_pct"])
    )

    predicted_rain_mm = rain_output["predicted_rainfall_mm"]
    heavy_rain_prob = rain_output["heavy_rain_probability_pct"]

    # Allow manual override if rain gauge reading is available
    effective_rainfall = override_rainfall_mm if override_rainfall_mm is not None else predicted_rain_mm

    # -------------------------------------------------------------
    # Stage 2: AI/ML Flood Inundation Risk Prediction
    # -------------------------------------------------------------
    flood_output = predict_flood_risk(
        rainfall_mm=float(effective_rainfall),
        temperature_c=float(weather_data["temperature_c"]),
        humidity_pct=float(weather_data["humidity_pct"]),
        elevation_m=float(location_data["elevation_m"]),
        slope_deg=float(location_data["slope_deg"]),
        historical_flood=int(location_data["historical_flood"])
    )

    risk_level = flood_output["predicted_risk_level"]
    risk_probabilities = flood_output["risk_probabilities"]
    high_risk_prob = flood_output["high_risk_probability_pct"]

    # Calculate overall flood probability score
    # High risk probability + 0.5 * Moderate risk probability
    flood_prob_score = round(
        risk_probabilities.get("High", 0.0) + (0.5 * risk_probabilities.get("Moderate", 0.0)),
        1
    )

    # -------------------------------------------------------------
    # Stage 3: Civic Early Warning Advisory
    # -------------------------------------------------------------
    advisory = generate_early_warning_advisory(
        rainfall_mm=effective_rainfall,
        heavy_rain_prob=heavy_rain_prob,
        flood_risk_level=risk_level
    )

    result = {
        "location_name": location_data.get("name", "Unknown Station"),
        "latitude": float(location_data.get("latitude", 12.9716)),
        "longitude": float(location_data.get("longitude", 77.5946)),
        "elevation_m": float(location_data.get("elevation_m", 900.0)),
        "slope_deg": float(location_data.get("slope_deg", 2.0)),
        "historical_flood": int(location_data.get("historical_flood", 0)),
        "temperature_c": float(weather_data["temperature_c"]),
        "humidity_pct": float(weather_data["humidity_pct"]),
        "pressure_hpa": float(weather_data["pressure_hpa"]),
        "wind_speed_kmh": float(weather_data["wind_speed_kmh"]),
        "cloud_cover_pct": float(weather_data["cloud_cover_pct"]),
        "predicted_rainfall_mm": effective_rainfall,
        "heavy_rain_probability": heavy_rain_prob,
        "flood_risk_level": risk_level,
        "flood_risk_probability": flood_prob_score,
        "risk_probabilities": risk_probabilities,
        "advisory": advisory
    }

    # -------------------------------------------------------------
    # Stage 4: Persist to SQLite Database
    # -------------------------------------------------------------
    if save_to_db:
        try:
            record_id = insert_prediction(result)
            result["db_record_id"] = record_id
            logger.info(f"Saved prediction #{record_id} for '{result['location_name']}' [{risk_level} Risk]")
        except Exception as e:
            logger.error(f"Failed to log prediction to SQLite: {e}")

    return result


def predict_all_monitoring_stations(
    weather_data: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Computes flood inundation risk across all registered monitoring stations
    simultaneously for real-time map visualization.
    """
    stations = get_all_stations()
    predictions = []

    for stn in stations:
        pred = run_integrated_prediction(
            location_data=stn,
            weather_data=weather_data,
            save_to_db=False  # Avoid cluttering DB on bulk map render
        )
        predictions.append(pred)

    return predictions


if __name__ == "__main__":
    print("=" * 65)
    print("AI/ML MVP - Testing Integrated Prediction Pipeline (Phase 6)")
    print("=" * 65)

    sample_location = {
        "name": "Silk Board Junction",
        "latitude": 12.9176,
        "longitude": 77.6238,
        "elevation_m": 895.0,
        "slope_deg": 1.2,
        "historical_flood": 1
    }

    sample_weather = {
        "temperature_c": 25.0,
        "humidity_pct": 94.0,
        "pressure_hpa": 997.0,
        "wind_speed_kmh": 32.0,
        "cloud_cover_pct": 95.0
    }

    output = run_integrated_prediction(sample_location, sample_weather, save_to_db=True)

    print("\n--- Integrated Prediction Output ---")
    print(f"  • Monitored Station       : {output['location_name']}")
    print(f"  • Predicted 24h Rainfall  : {output['predicted_rainfall_mm']} mm")
    print(f"  • Heavy Rain Probability  : {output['heavy_rain_probability']}%")
    print(f"  • Inundation Risk Level   : {output['flood_risk_level']}")
    print(f"  • Flood Risk Score        : {output['flood_risk_probability']}%")
    print(f"  • Risk Distribution       : {output['risk_probabilities']}")
    print(f"  • Early Warning Advisory  : {output['advisory']}")
    print(f"  • Database Record ID      : #{output.get('db_record_id')}")
    print("=" * 65)
