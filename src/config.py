import os
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DATABASE_DIR = DATA_DIR

# Ensure necessary directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# File Paths
WEATHER_DATA_PATH = DATA_DIR / "weather_rainfall_data.csv"
FLOOD_DATA_PATH = DATA_DIR / "flood_risk_data.csv"
DB_PATH = DATABASE_DIR / "predictions.db"

RAINFALL_MODEL_PATH = MODELS_DIR / "rainfall_model.pkl"
FLOOD_MODEL_PATH = MODELS_DIR / "flood_model.pkl"
PREPROCESSORS_PATH = MODELS_DIR / "preprocessors.pkl"

# ==============================================================================
# 2. FEATURE DEFINITIONS
# ==============================================================================
WEATHER_FEATURES = [
    "Temperature_C",
    "Humidity_pct",
    "Atmospheric_Pressure_hPa",
    "Wind_Speed_kmh",
    "Cloud_Cover_pct"
]

FLOOD_FEATURES = [
    "Rainfall_mm",
    "Temperature_C",
    "Humidity_pct",
    "Elevation_m",
    "Slope_deg",
    "Historical_Flood"
]

# Risk Target Classes
RISK_CLASSES = ["High", "Low", "Moderate"]
RISK_COLORS = {
    "Low": "#28a745",       # Green
    "Moderate": "#ffc107",  # Amber / Yellow
    "High": "#dc3545"       # Red
}

# ==============================================================================
# 3. METEOROLOGICAL & HYDROLOGICAL THRESHOLDS (IMD Standards)
# ==============================================================================
# India Meteorological Department (IMD) 24-hr Rainfall Criteria (in mm)
IMD_THRESHOLDS = {
    "LIGHT_RAIN": 7.5,
    "MODERATE_RAIN": 35.5,
    "HEAVY_RAIN": 64.5,
    "VERY_HEAVY_RAIN": 115.5,
    "EXTREMELY_HEAVY_RAIN": 204.4
}

# Threshold used for binary heavy rain classification
HEAVY_RAIN_THRESHOLD = IMD_THRESHOLDS["HEAVY_RAIN"]

# Hydrological Inundation Risk Score Cutoffs
FLOOD_RISK_CUTOFFS = {
    "LOW_MAX": 0.42,
    "MODERATE_MAX": 0.70
}

# ==============================================================================
# 4. MODEL HYPERPARAMETERS (Easily tunable for scaling)
# ==============================================================================
MODEL_CONFIG = {
    "random_state": 42,
    "test_size": 0.2,
    "rainfall_regressor": {
        "n_estimators": 120,
        "max_depth": 10,
        "min_samples_split": 4,
        "n_jobs": -1
    },
    "rainfall_classifier": {
        "n_estimators": 100,
        "max_depth": 8,
        "class_weight": "balanced",
        "n_jobs": -1
    },
    "flood_classifier": {
        "n_estimators": 150,
        "max_depth": 10,
        "min_samples_split": 3,
        "class_weight": "balanced",
        "n_jobs": -1
    }
}

# ==============================================================================
# 5. SCALABLE REGIONAL MONITORING STATIONS REGISTRY
# ==============================================================================
# Easily extend this registry with any city, ward, or basin coordinates
MONITORING_STATIONS = [
    {
        "id": "STN_001",
        "name": "Silk Board Junction",
        "city": "Bengaluru",
        "latitude": 12.9176,
        "longitude": 77.6238,
        "elevation_m": 895.0,
        "slope_deg": 1.2,
        "historical_flood": 1,
        "description": "Major highway bottleneck with low-lying arterial underpass."
    },
    {
        "id": "STN_002",
        "name": "Bellandur Lake Catchment",
        "city": "Bengaluru",
        "latitude": 12.9365,
        "longitude": 77.6728,
        "elevation_m": 880.0,
        "slope_deg": 1.0,
        "historical_flood": 1,
        "description": "Downstream lake basin vulnerable to overflow runoff."
    },
    {
        "id": "STN_003",
        "name": "Kaggadasapura Valley",
        "city": "Bengaluru",
        "latitude": 12.9842,
        "longitude": 77.6811,
        "elevation_m": 890.0,
        "slope_deg": 1.5,
        "historical_flood": 1,
        "description": "Valley depression with residential stormwater inflow."
    },
    {
        "id": "STN_004",
        "name": "Hebbal Low Basin",
        "city": "Bengaluru",
        "latitude": 13.0358,
        "longitude": 77.5970,
        "elevation_m": 905.0,
        "slope_deg": 2.0,
        "historical_flood": 1,
        "description": "Lake feeder channel and flyover base."
    },
    {
        "id": "STN_005",
        "name": "HSR Sector 6 Depressions",
        "city": "Bengaluru",
        "latitude": 12.9116,
        "longitude": 77.6389,
        "elevation_m": 898.0,
        "slope_deg": 1.4,
        "historical_flood": 1,
        "description": "Dense layout built across historic drainage pathways."
    },
    {
        "id": "STN_006",
        "name": "Indiranagar 100ft Area",
        "city": "Bengaluru",
        "latitude": 12.9719,
        "longitude": 77.6412,
        "elevation_m": 922.0,
        "slope_deg": 3.8,
        "historical_flood": 0,
        "description": "Moderate slope terrain with active storm sewer lines."
    },
    {
        "id": "STN_007",
        "name": "Whitefield IT Corridor",
        "city": "Bengaluru",
        "latitude": 12.9698,
        "longitude": 77.7500,
        "elevation_m": 915.0,
        "slope_deg": 3.2,
        "historical_flood": 0,
        "description": "Elevated tech plateau with moderate gradient."
    },
    {
        "id": "STN_008",
        "name": "Majestic Central Bus Terminus",
        "city": "Bengaluru",
        "latitude": 12.9767,
        "longitude": 77.5713,
        "elevation_m": 930.0,
        "slope_deg": 4.1,
        "historical_flood": 0,
        "description": "High ridge transit terminal with high natural discharge."
    },
    {
        "id": "STN_009",
        "name": "Electronic City Phase 1",
        "city": "Bengaluru",
        "latitude": 12.8452,
        "longitude": 77.6602,
        "elevation_m": 910.0,
        "slope_deg": 2.8,
        "historical_flood": 0,
        "description": "Industrial zone with dedicated secondary stormwater drains."
    },
    {
        "id": "STN_010",
        "name": "Yelahanka Old Town",
        "city": "Bengaluru",
        "latitude": 13.1007,
        "longitude": 77.5963,
        "elevation_m": 912.0,
        "slope_deg": 2.2,
        "historical_flood": 1,
        "description": "Historical lake bed perimeter prone to seasonal inundation."
    },
    {
        "id": "STN_011",
        "name": "KR Puram Lake Inflow",
        "city": "Bengaluru",
        "latitude": 13.0075,
        "longitude": 77.7031,
        "elevation_m": 885.0,
        "slope_deg": 1.1,
        "historical_flood": 1,
        "description": "Railway and lake interface with slow drainage."
    },
    {
        "id": "STN_012",
        "name": "Sadashivanagar Ridge",
        "city": "Bengaluru",
        "latitude": 13.0068,
        "longitude": 77.5813,
        "elevation_m": 948.0,
        "slope_deg": 5.5,
        "historical_flood": 0,
        "description": "High elevation ridge topography with zero inundation risk."
    }
]
