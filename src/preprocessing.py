"""
Data Preprocessing Module for Rainfall and Flood Risk MVP
=========================================================
File: src/preprocessing.py

Responsibilities:
1. Load and validate atmospheric weather & flood risk datasets using centralized config.
2. Check for missing values and clean data if required.
3. Feature selection and train/test splitting (80/20 stratified).
4. Feature standardization using StandardScaler.
5. Target label encoding using LabelEncoder.
6. Persistence of transformers (scalers, encoders) to `models/` for inference.
"""

import os
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib

from src.config import (
    WEATHER_DATA_PATH,
    FLOOD_DATA_PATH,
    PREPROCESSORS_PATH,
    WEATHER_FEATURES,
    FLOOD_FEATURES,
    MODEL_CONFIG
)
from src.utils import get_logger

logger = get_logger("Preprocessing")


def load_and_preprocess_rainfall_data(
    data_path: str = str(WEATHER_DATA_PATH),
    test_size: float = MODEL_CONFIG["test_size"],
    random_state: int = MODEL_CONFIG["random_state"]
) -> Dict[str, Any]:
    """
    Loads weather data, splits it into training and test sets, and scales features.
    
    Returns:
        dict: Containing X_train, X_test, y_train_reg, y_test_reg (Rainfall_mm),
              y_train_clf, y_test_clf (Heavy_Rainfall), scaler, and feature names.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Weather dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    
    # Missing value handling
    df[WEATHER_FEATURES] = df[WEATHER_FEATURES].fillna(df[WEATHER_FEATURES].median())
    df["Rainfall_mm"] = df["Rainfall_mm"].fillna(0.0)
    df["Heavy_Rainfall"] = df["Heavy_Rainfall"].fillna(0).astype(int)

    X = df[WEATHER_FEATURES].values
    y_reg = df["Rainfall_mm"].values
    y_clf = df["Heavy_Rainfall"].values

    # Stratified split based on binary heavy rain target
    (
        X_train, X_test,
        y_train_reg, y_test_reg,
        y_train_clf, y_test_clf
    ) = train_test_split(
        X, y_reg, y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf
    )

    # Fit scaler on training data only to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Rainfall data loaded: {len(X_train)} train samples, {len(X_test)} test samples.")
    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "y_train_reg": y_train_reg,
        "y_test_reg": y_test_reg,
        "y_train_clf": y_train_clf,
        "y_test_clf": y_test_clf,
        "scaler": scaler,
        "feature_names": WEATHER_FEATURES
    }


def load_and_preprocess_flood_data(
    data_path: str = str(FLOOD_DATA_PATH),
    test_size: float = MODEL_CONFIG["test_size"],
    random_state: int = MODEL_CONFIG["random_state"]
) -> Dict[str, Any]:
    """
    Loads flood risk data, encodes multiclass target (Low, Moderate, High),
    splits into train/test sets, and standardizes features.
    
    Returns:
        dict: Containing X_train, X_test, y_train, y_test, scaler, label_encoder,
              class names, and feature names.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Flood risk dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    # Missing value handling
    df[FLOOD_FEATURES] = df[FLOOD_FEATURES].fillna(df[FLOOD_FEATURES].median())
    df["Risk_Level"] = df["Risk_Level"].fillna("Low")

    X = df[FLOOD_FEATURES].values
    y_raw = df["Risk_Level"].values

    # Encode target labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)

    # Stratified split preserving class distributions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded
    )

    # Standardize numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Flood data loaded: {len(X_train)} train samples, {len(X_test)} test samples.")
    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "classes": list(label_encoder.classes_),
        "feature_names": FLOOD_FEATURES
    }


def save_preprocessors(
    rainfall_scaler: StandardScaler,
    flood_scaler: StandardScaler,
    flood_encoder: LabelEncoder,
    save_path: str = str(PREPROCESSORS_PATH)
) -> str:
    """
    Saves all fitted scalers and encoders in a single serialized dictionary.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    payload = {
        "rainfall_scaler": rainfall_scaler,
        "flood_scaler": flood_scaler,
        "flood_encoder": flood_encoder,
        "weather_features": WEATHER_FEATURES,
        "flood_features": FLOOD_FEATURES,
        "flood_classes": list(flood_encoder.classes_)
    }
    joblib.dump(payload, save_path)
    logger.info(f"Preprocessor bundle successfully saved to: {save_path}")
    return save_path


def load_preprocessors(
    load_path: str = str(PREPROCESSORS_PATH)
) -> Dict[str, Any]:
    """
    Loads saved scalers and encoders from disk for deployment and inference.
    """
    if not os.path.exists(load_path):
        raise FileNotFoundError(f"Preprocessor bundle not found at: {load_path}")
    return joblib.load(load_path)


if __name__ == "__main__":
    logger.info("Running scalable preprocessing pipeline validation...")
    w_data = load_and_preprocess_rainfall_data()
    f_data = load_and_preprocess_flood_data()
    bundle_path = save_preprocessors(w_data["scaler"], f_data["scaler"], f_data["label_encoder"])
    logger.info("Pipeline validation complete.")
