"""
Utility Functions for Heavy Rainfall & Inundation Prediction System
==================================================================
File: src/utils.py

Provides common helpers for:
1. System logging with clean formatting.
2. Generating civic early warning advisories based on predicted risk.
3. Evaluating ML models with standard multi-class metrics.
"""

import logging
import sys
from typing import Dict, Any
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def get_logger(name: str = "RainfallFloodMVP") -> logging.Logger:
    """Configures a standardized console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
    return logger


def generate_early_warning_advisory(
    rainfall_mm: float,
    heavy_rain_prob: float,
    flood_risk_level: str
) -> str:
    """
    Generates a clear, actionable civic early warning advisory
    based on the predicted rainfall and flood inundation risk.
    """
    if flood_risk_level == "High":
        if rainfall_mm >= 64.5:
            return "RED ALERT: Severe inundation probable due to heavy storm runoff. Clear underpasses and deploy mobile drainage pumps immediately."
        else:
            return "ORANGE ALERT: High local inundation risk due to terrain depression & drainage bottleneck. Avoid low-lying basements."
    elif flood_risk_level == "Moderate":
        if heavy_rain_prob >= 50.0:
            return "YELLOW ALERT: Moderate waterlogging anticipated. Slow traffic near road underpasses. Municipal staff on standby."
        else:
            return "ADVISORY: Localized street ponding possible. Standard traffic precautions advised."
    else:
        return "GREEN: Normal conditions. Standard drainage capacity adequate. No flood hazard detected."


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list
) -> Dict[str, Any]:
    """
    Computes Accuracy, Precision, Recall, F1-Score (macro & weighted), and Confusion Matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names
    }


if __name__ == "__main__":
    logger = get_logger("UtilsTest")
    logger.info("Testing utility helpers...")
    adv = generate_early_warning_advisory(75.0, 85.0, "High")
    logger.info(f"Sample Advisory: {adv}")
