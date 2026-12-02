"""
Rainfall Prediction ML Model (College-Level MVP)
================================================
File: src/rainfall_model.py

Objectives:
1. Train a Random Forest Regressor to predict rainfall amount (mm).
2. Train a Random Forest Classifier to predict Heavy Rainfall Probability (>= 64.5 mm IMD criteria).
3. Compute college-level evaluation metrics:
   - Regression: MAE (Mean Absolute Error), RMSE, R2 Score.
   - Classification: Accuracy, Precision, Recall, F1-Score, ROC-AUC.
4. Save the trained model bundle to `models/rainfall_model.pkl`.
"""

import os
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
import joblib

from src.config import RAINFALL_MODEL_PATH, WEATHER_FEATURES
from src.preprocessing import load_and_preprocess_rainfall_data
from src.utils import get_logger

logger = get_logger("RainfallModel")


def train_rainfall_models() -> Tuple[RandomForestRegressor, RandomForestClassifier, Dict[str, Any]]:
    """
    Trains both rainfall regression and heavy rainfall classification models
    using beginner-friendly, robust Random Forest estimators.
    """
    logger.info("Loading preprocessed weather and rainfall data...")
    data = load_and_preprocess_rainfall_data()
    
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train_reg = data["y_train_reg"]
    y_test_reg = data["y_test_reg"]
    y_train_clf = data["y_train_clf"]
    y_test_clf = data["y_test_clf"]
    scaler = data["scaler"]

    # ---------------------------------------------------------
    # 1. Rainfall Quantity Model (Random Forest Regressor)
    # ---------------------------------------------------------
    logger.info("Training Random Forest Regressor (Predicting Rainfall in mm)...")
    regressor = RandomForestRegressor(
        n_estimators=100,
        max_depth=8,
        min_samples_split=4,
        random_state=42,
        n_jobs=-1
    )
    regressor.fit(X_train, y_train_reg)
    y_pred_reg = regressor.predict(X_test)

    # Regression Metrics
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    rmse = root_mean_squared_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)

    # ---------------------------------------------------------
    # 2. Heavy Rainfall Probability Model (Random Forest Classifier)
    # ---------------------------------------------------------
    logger.info("Training Random Forest Classifier (Predicting Heavy Rain >= 64.5mm)...")
    classifier = RandomForestClassifier(
        n_estimators=100,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    classifier.fit(X_train, y_train_clf)
    y_pred_clf = classifier.predict(X_test)
    y_pred_prob = classifier.predict_proba(X_test)[:, 1]

    # Classification Metrics
    acc = accuracy_score(y_test_clf, y_pred_clf)
    prec = precision_score(y_test_clf, y_pred_clf, zero_division=0)
    rec = recall_score(y_test_clf, y_pred_clf, zero_division=0)
    f1 = f1_score(y_test_clf, y_pred_clf, zero_division=0)
    roc_auc = roc_auc_score(y_test_clf, y_pred_prob)

    metrics = {
        "regression": {
            "MAE_mm": round(float(mae), 2),
            "RMSE_mm": round(float(rmse), 2),
            "R2_Score": round(float(r2), 3)
        },
        "classification": {
            "Accuracy": round(float(acc * 100), 2),
            "Precision": round(float(prec * 100), 2),
            "Recall": round(float(rec * 100), 2),
            "F1_Score": round(float(f1 * 100), 2),
            "ROC_AUC": round(float(roc_auc * 100), 2)
        }
    }

    # ---------------------------------------------------------
    # 3. Persist Model Bundle to Disk
    # ---------------------------------------------------------
    model_bundle = {
        "regressor": regressor,
        "classifier": classifier,
        "scaler": scaler,
        "features": WEATHER_FEATURES,
        "metrics": metrics
    }
    os.makedirs(os.path.dirname(RAINFALL_MODEL_PATH), exist_ok=True)
    joblib.dump(model_bundle, str(RAINFALL_MODEL_PATH))
    logger.info(f"Rainfall model bundle successfully saved to: {RAINFALL_MODEL_PATH}")

    return regressor, classifier, metrics


def predict_rainfall(
    temperature_c: float,
    humidity_pct: float,
    pressure_hpa: float,
    wind_speed_kmh: float,
    cloud_cover_pct: float
) -> Dict[str, Any]:
    """
    Convenience function to predict rainfall and heavy rain probability for any weather input.
    """
    if not os.path.exists(RAINFALL_MODEL_PATH):
        raise FileNotFoundError("Rainfall model not trained yet. Run train_rainfall_models() first.")

    bundle = joblib.load(str(RAINFALL_MODEL_PATH))
    regressor = bundle["regressor"]
    classifier = bundle["classifier"]
    scaler = bundle["scaler"]

    raw_input = np.array([[temperature_c, humidity_pct, pressure_hpa, wind_speed_kmh, cloud_cover_pct]])
    scaled_input = scaler.transform(raw_input)

    pred_rainfall = float(regressor.predict(scaled_input)[0])
    pred_heavy_prob = float(classifier.predict_proba(scaled_input)[0][1]) * 100.0

    return {
        "predicted_rainfall_mm": round(max(0.0, pred_rainfall), 1),
        "heavy_rain_probability_pct": round(pred_heavy_prob, 1),
        "is_heavy_rain": pred_heavy_prob >= 50.0
    }


if __name__ == "__main__":
    print("=" * 65)
    print("AI/ML MVP - Training Rainfall Prediction Model (Phase 3)")
    print("=" * 65)
    
    reg, clf, metrics = train_rainfall_models()

    print("\n--- Model 1A: Rainfall Quantity Regressor Metrics ---")
    print(f"  • Mean Absolute Error (MAE) : {metrics['regression']['MAE_mm']} mm")
    print(f"  • Root Mean Squared Error   : {metrics['regression']['RMSE_mm']} mm")
    print(f"  • R-Squared (R2) Score      : {metrics['regression']['R2_Score']}")

    print("\n--- Model 1B: Heavy Rainfall Classifier Metrics ---")
    print(f"  • Accuracy                  : {metrics['classification']['Accuracy']}%")
    print(f"  • Precision                 : {metrics['classification']['Precision']}%")
    print(f"  • Recall                    : {metrics['classification']['Recall']}%")
    print(f"  • F1-Score                  : {metrics['classification']['F1_Score']}%")
    print(f"  • ROC-AUC                   : {metrics['classification']['ROC_AUC']}%")

    print("\n--- Live Test Verification on Sample Monsoon Weather ---")
    # Sample monsoon conditions: Temp=26C, Humidity=92%, Pressure=998hPa, Wind=28km/h, Clouds=90%
    sample_result = predict_rainfall(
        temperature_c=26.0,
        humidity_pct=92.0,
        pressure_hpa=998.0,
        wind_speed_kmh=28.0,
        cloud_cover_pct=90.0
    )
    print(f"  • Sample Input: Temp=26°C, Humidity=92%, Pressure=998hPa, Wind=28km/h, Clouds=90%")
    print(f"  • Predicted Rainfall       : {sample_result['predicted_rainfall_mm']} mm")
    print(f"  • Heavy Rain Probability   : {sample_result['heavy_rain_probability_pct']}%")
    print(f"  • Heavy Rain Warning (>50%): {'YES [ALERT]' if sample_result['is_heavy_rain'] else 'NO [NORMAL]'}")
    print("=" * 65)
