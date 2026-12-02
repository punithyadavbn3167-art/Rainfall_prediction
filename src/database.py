"""
Database Management Module for Heavy Rainfall & Inundation Prediction System
============================================================================
File: src/database.py

Provides scalable SQLite persistence for:
1. Recording every early-warning prediction and alert.
2. Managing the regional monitoring stations registry.
3. Querying audit trails and real-time dashboard history.
"""

import sqlite3
from typing import List, Dict, Any, Optional
import pandas as pd
from src.config import DB_PATH, MONITORING_STATIONS


def get_db_connection() -> sqlite3.Connection:
    """Creates a thread-safe connection to the SQLite database."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_database() -> None:
    """Initializes tables for predictions and monitoring stations if not existing."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Prediction History Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            location_name TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            temperature_c REAL,
            humidity_pct REAL,
            pressure_hpa REAL,
            wind_speed_kmh REAL,
            cloud_cover_pct REAL,
            predicted_rainfall_mm REAL NOT NULL,
            heavy_rain_probability REAL NOT NULL,
            elevation_m REAL,
            slope_deg REAL,
            historical_flood INTEGER,
            flood_risk_level TEXT NOT NULL,
            flood_risk_probability REAL NOT NULL,
            advisory TEXT
        )
    """)

    # 2. Monitoring Stations Registry Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS stations (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            latitude REAL NOT NULL,
            longitude REAL NOT NULL,
            elevation_m REAL NOT NULL,
            slope_deg REAL NOT NULL,
            historical_flood INTEGER NOT NULL,
            description TEXT
        )
    """)

    # Seed default stations from config if empty
    cursor.execute("SELECT COUNT(*) FROM stations")
    count = cursor.fetchone()[0]
    if count == 0:
        for stn in MONITORING_STATIONS:
            cursor.execute("""
                INSERT OR IGNORE INTO stations (
                    id, name, city, latitude, longitude, elevation_m, slope_deg, historical_flood, description
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                stn["id"], stn["name"], stn["city"], stn["latitude"], stn["longitude"],
                stn["elevation_m"], stn["slope_deg"], stn["historical_flood"], stn["description"]
            ))

    # Seed initial prediction history for college MVP demo if fewer than 5 records
    cursor.execute("SELECT COUNT(*) FROM predictions")
    pred_count = cursor.fetchone()[0]
    if pred_count < 5:
        demo_records = [
            ("Silk Board Junction", 12.9176, 77.6238, 24.0, 96.0, 995.0, 36.0, 98.0, 88.5, 92.4, 895.0, 1.2, 1, "High", 96.2, "RED ALERT: Severe inundation probable due to heavy storm runoff. Clear underpasses and deploy mobile drainage pumps immediately."),
            ("Bellandur Lake Catchment", 12.9365, 77.6728, 25.0, 94.0, 997.0, 30.0, 92.0, 72.0, 84.1, 880.0, 1.0, 1, "High", 91.5, "RED ALERT: Severe inundation probable due to heavy storm runoff. Clear underpasses and deploy mobile drainage pumps immediately."),
            ("Kaggadasapura Valley", 12.9842, 77.6811, 26.0, 88.0, 1002.0, 24.0, 85.0, 54.2, 38.6, 890.0, 1.5, 1, "Moderate", 64.8, "YELLOW ALERT: Moderate waterlogging anticipated. Slow traffic near road underpasses. Municipal staff on standby."),
            ("Hebbal Low Basin", 13.0358, 77.5970, 25.5, 89.0, 1000.0, 22.0, 82.0, 48.0, 22.5, 905.0, 2.0, 1, "Moderate", 58.2, "YELLOW ALERT: Moderate waterlogging anticipated. Slow traffic near road underpasses. Municipal staff on standby."),
            ("HSR Sector 6 Depressions", 12.9116, 77.6389, 24.8, 92.0, 998.0, 28.0, 90.0, 68.4, 76.8, 898.0, 1.4, 1, "High", 87.3, "RED ALERT: Severe inundation probable due to heavy storm runoff. Clear underpasses and deploy mobile drainage pumps immediately."),
            ("Indiranagar 100ft Area", 12.9719, 77.6412, 27.5, 76.0, 1006.0, 15.0, 65.0, 28.0, 8.4, 922.0, 3.8, 0, "Low", 18.5, "GREEN: Normal conditions. Standard drainage capacity adequate. No flood hazard detected."),
            ("Whitefield IT Corridor", 12.9698, 77.7500, 28.0, 74.0, 1008.0, 14.0, 60.0, 22.5, 4.2, 915.0, 3.2, 0, "Low", 22.0, "GREEN: Normal conditions. Standard drainage capacity adequate. No flood hazard detected."),
            ("Majestic Central Bus Terminus", 12.9767, 77.5713, 29.0, 68.0, 1010.0, 12.0, 50.0, 14.0, 1.8, 930.0, 4.1, 0, "Low", 12.4, "GREEN: Normal conditions. Standard drainage capacity adequate. No flood hazard detected."),
            ("Sadashivanagar Ridge", 13.0068, 77.5813, 31.0, 52.0, 1012.0, 10.0, 35.0, 4.2, 0.4, 948.0, 5.5, 0, "Low", 6.2, "GREEN: Normal conditions. Standard drainage capacity adequate. No flood hazard detected.")
        ]
        for rec in demo_records:
            cursor.execute("""
                INSERT INTO predictions (
                    location_name, latitude, longitude,
                    temperature_c, humidity_pct, pressure_hpa, wind_speed_kmh, cloud_cover_pct,
                    predicted_rainfall_mm, heavy_rain_probability,
                    elevation_m, slope_deg, historical_flood,
                    flood_risk_level, flood_risk_probability, advisory
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, rec)

    conn.commit()
    conn.close()


def insert_prediction(data: Dict[str, Any]) -> int:
    """Inserts a new prediction log into the SQLite database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            location_name, latitude, longitude,
            temperature_c, humidity_pct, pressure_hpa, wind_speed_kmh, cloud_cover_pct,
            predicted_rainfall_mm, heavy_rain_probability,
            elevation_m, slope_deg, historical_flood,
            flood_risk_level, flood_risk_probability, advisory
        ) VALUES (
            :location_name, :latitude, :longitude,
            :temperature_c, :humidity_pct, :pressure_hpa, :wind_speed_kmh, :cloud_cover_pct,
            :predicted_rainfall_mm, :heavy_rain_probability,
            :elevation_m, :slope_deg, :historical_flood,
            :flood_risk_level, :flood_risk_probability, :advisory
        )
    """, data)

    conn.commit()
    record_id = cursor.lastrowid
    conn.close()
    return record_id


def get_recent_predictions(limit: int = 50) -> pd.DataFrame:
    """Retrieves recent predictions as a pandas DataFrame for the Streamlit dashboard."""
    conn = get_db_connection()
    query = f"""
        SELECT 
            id,
            timestamp,
            location_name AS "Location",
            predicted_rainfall_mm AS "Rainfall (mm)",
            heavy_rain_probability AS "Heavy Rain Prob (%)",
            flood_risk_level AS "Risk Level",
            flood_risk_probability AS "Risk Score (%)",
            advisory AS "Advisory"
        FROM predictions
        ORDER BY id DESC
        LIMIT {limit}
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def get_all_stations() -> List[Dict[str, Any]]:
    """Fetches all registered monitoring stations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM stations ORDER BY name ASC")
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


if __name__ == "__main__":
    print("Testing Database Module...")
    init_database()
    stations = get_all_stations()
    print(f"[OK] Database initialized at: {DB_PATH}")
    print(f"[OK] Total registered stations loaded: {len(stations)}")
