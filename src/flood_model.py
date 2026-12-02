"""
Flood Inundation Risk ML Model (College-Level MVP)
==================================================
File: src/flood_model.py

Objectives:
1. Train a Random Forest Multi-class Classifier to predict Flood Risk Level:
   - Low Risk
   - Moderate Risk
   - High Risk
2. Input Features:
   - Rainfall (mm)
   - Temperature (°C)
   - Humidity (%)
   - Elevation (m)
   - Slope (degrees)
   - Historical Flood Indicator (0 or 1)
3. Compute Comprehensive College-Level Metrics:
   - Overall Accuracy
   - Macro & Weighted Precision, Recall, F1-Score
   - Full 3x3 Confusion Matrix
4. Persist the trained model bundle to `models/flood_model.pkl`.
"""

import os
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

from src.config import FLOOD_MODEL_PATH, FLOOD_FEATURES
from src.preprocessing import load_and_preprocess_flood_data
from src.utils import get_logger, compute_classification_metrics

logger = get_logger("FloodModel")


def train_flood_model() -> Tuple[RandomForestClassifier, Dict[str, Any]]:
    """
    Trains a beginner-friendly, high-performance Random Forest Classifier
    for 3-tier flood inundation risk classification.
    """
    logger.info("Loading preprocessed flood and geographical data...")
    data = load_and_preprocess_flood_data()

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    scaler = data["scaler"]
    label_encoder = data["label_encoder"]
    class_names = data["classes"]

    logger.info("Training Random Forest Classifier on 6 Hydrological Features...")
    classifier = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_split=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    classifier.fit(X_train, y_train)

    # Predictions on unseen test set
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)

    # Compute comprehensive evaluation metrics
    metrics = compute_classification_metrics(y_test, y_pred, class_names=class_names)
    report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    # Feature Importance ranking
    importances = classifier.feature_importances_
    feature_importance_dict = {
        name: round(float(imp * 100), 2)
        for name, imp in sorted(zip(FLOOD_FEATURES, importances), key=lambda x: x[1], reverse=True)
    }

    # Save model bundle
    bundle = {
        "model": classifier,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "features": FLOOD_FEATURES,
        "classes": class_names,
        "metrics": metrics,
        "classification_report": report_dict,
        "feature_importances": feature_importance_dict
    }

    os.makedirs(os.path.dirname(FLOOD_MODEL_PATH), exist_ok=True)
    joblib.dump(bundle, str(FLOOD_MODEL_PATH))
    logger.info(f"Flood risk model saved successfully to: {FLOOD_MODEL_PATH}")

    return classifier, bundle


def predict_flood_risk(
    rainfall_mm: float,
    temperature_c: float,
    humidity_pct: float,
    elevation_m: float,
    slope_deg: float,
    historical_flood: int
) -> Dict[str, Any]:
    """
    Inference helper to predict risk level and class probabilities for any site.
    """
    if not os.path.exists(FLOOD_MODEL_PATH):
        raise FileNotFoundError("Flood model not trained yet. Run train_flood_model() first.")

    bundle = joblib.load(str(FLOOD_MODEL_PATH))
    model = bundle["model"]
    scaler = bundle["scaler"]
    encoder = bundle["label_encoder"]
    classes = bundle["classes"]

    raw_input = np.array([[
        rainfall_mm, temperature_c, humidity_pct, elevation_m, slope_deg, historical_flood
    ]])
    scaled_input = scaler.transform(raw_input)

    pred_class_idx = model.predict(scaled_input)[0]
    pred_risk_level = encoder.inverse_transform([pred_class_idx])[0]
    probabilities = model.predict_proba(scaled_input)[0]

    prob_dict = {
        cls_name: round(float(prob * 100), 1)
        for cls_name, prob in zip(classes, probabilities)
    }

    # Primary flood probability (High + Moderate probability)
    high_risk_prob = prob_dict.get("High", 0.0)

    return {
        "predicted_risk_level": pred_risk_level,
        "risk_probabilities": prob_dict,
        "high_risk_probability_pct": high_risk_prob
    }


if __name__ == "__main__":
    print("=" * 65)
    print("AI/ML MVP - Training Flood Inundation Model (Phase 4)")
    print("=" * 65)

    clf, bundle = train_flood_model()
    metrics = bundle["metrics"]
    classes = bundle["classes"]
    cm = np.array(metrics["confusion_matrix"])

    print("\n--- Flood Risk Model Multi-Class Evaluation Metrics ---")
    print(f"  • Overall Accuracy   : {metrics['accuracy'] * 100:.2f}%")
    print(f"  • Macro Precision    : {metrics['precision_macro'] * 100:.2f}%")
    print(f"  • Macro Recall       : {metrics['recall_macro'] * 100:.2f}%")
    print(f"  • Macro F1-Score     : {metrics['f1_macro'] * 100:.2f}%")
    print(f"  • Weighted F1-Score  : {metrics['f1_weighted'] * 100:.2f}%")

    print("\n--- Confusion Matrix (Ground Truth vs Predicted) ---")
    header = f"{'':<12}" + "".join([f"{c:>12}" for c in classes])
    print(header)
    for i, row_label in enumerate(classes):
        row_str = f"{row_label:<12}" + "".join([f"{val:>12}" for val in cm[i]])
        print(row_str)

    print("\n--- Feature Importance (What Drives Flooding Most?) ---")
    for feat, imp in bundle["feature_importances"].items():
        print(f"  • {feat:<22}: {imp}%")

    print("\n--- Live Test Verification on High-Risk Scenario ---")
    # Scenario: Low basin (Silk Board), Elevation=885m, Slope=1.1 deg, Rain=85mm, Hist_Flood=1
    test_pred = predict_flood_risk(
        rainfall_mm=85.0,
        temperature_c=25.0,
        humidity_pct=92.0,
        elevation_m=885.0,
        slope_deg=1.1,
        historical_flood=1
    )
    print(f"  • Input: Rain=85mm, Temp=25°C, Hum=92%, Elev=885m, Slope=1.1°, HistFlood=1")
    print(f"  • Predicted Risk Level: {test_pred['predicted_risk_level']}")
    print(f"  • Probabilities       : {test_pred['risk_probabilities']}")
    print("=" * 65)
