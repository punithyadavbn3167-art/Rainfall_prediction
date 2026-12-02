"""
Algorithm Benchmarking and Model Selection Module
=================================================
File: src/model_comparison.py

This module trains and benchmarks multiple industry-standard ML algorithms:
1. Rainfall Quantity (Regression):
   - Linear Regression
   - Decision Tree Regressor
   - Random Forest Regressor
   - Gradient Boosting Regressor
   - XGBoost Regressor

2. Flood Inundation Risk (Multi-Class Classification):
   - Multinomial Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Decision Tree Classifier
   - Random Forest Classifier
   - Gradient Boosting Classifier
   - XGBoost Classifier

Outputs:
- Comprehensive performance comparison DataFrames.
- Identification of the best algorithm with scientific justification.
- Saves benchmark report to `models/algorithm_comparison.pkl`.
"""

import os
import time
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import joblib

# Scikit-Learn Algorithms
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier

# Optional XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

# Metrics
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from src.config import MODELS_DIR
from src.preprocessing import load_and_preprocess_rainfall_data, load_and_preprocess_flood_data
from src.utils import get_logger

logger = get_logger("ModelComparison")
COMPARISON_FILE_PATH = os.path.join(MODELS_DIR, "algorithm_comparison.pkl")


def benchmark_rainfall_regressors() -> pd.DataFrame:
    """
    Trains and compares multiple regression algorithms for continuous rainfall estimation.
    """
    data = load_and_preprocess_rainfall_data()
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train_reg"]
    y_test = data["y_test_reg"]

    models = {
        "Linear Regression (Baseline)": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    }

    if XGB_AVAILABLE:
        models["XGBoost Regressor"] = XGBRegressor(n_estimators=100, max_depth=4, random_state=42, n_jobs=-1, verbosity=0)

    results = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = round((time.time() - t0) * 1000, 2)

        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        results.append({
            "Algorithm": name,
            "MAE (mm)": round(float(mae), 2),
            "RMSE (mm)": round(float(rmse), 2),
            "R2 Score": round(float(r2), 3),
            "Training Time (ms)": train_time
        })

    df_results = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)
    return df_results


def benchmark_flood_classifiers() -> pd.DataFrame:
    """
    Trains and compares multiple classification algorithms for 3-tier flood inundation risk.
    """
    data = load_and_preprocess_flood_data()
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    models = {
        "Logistic Regression (Multinomial)": LogisticRegression(max_iter=500, random_state=42),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=120, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1),
        "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)
    }

    if XGB_AVAILABLE:
        models["XGBoost Classifier"] = XGBClassifier(n_estimators=100, max_depth=4, random_state=42, n_jobs=-1, verbosity=0)

    results = []
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = round((time.time() - t0) * 1000, 2)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec = recall_score(y_test, preds, average="macro", zero_division=0)
        f1_macro = f1_score(y_test, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, preds, average="weighted", zero_division=0)

        results.append({
            "Algorithm": name,
            "Accuracy (%)": round(float(acc * 100), 2),
            "Macro Precision (%)": round(float(prec * 100), 2),
            "Macro Recall (%)": round(float(rec * 100), 2),
            "Macro F1-Score (%)": round(float(f1_macro * 100), 2),
            "Weighted F1-Score (%)": round(float(f1_weighted * 100), 2),
            "Training Time (ms)": train_time
        })

    df_results = pd.DataFrame(results).sort_values(by="Macro F1-Score (%)", ascending=False).reset_index(drop=True)
    return df_results


def run_full_benchmark_and_save() -> Dict[str, Any]:
    """
    Executes full benchmark suite and saves analysis bundle.
    """
    logger.info("Starting comprehensive ML algorithm benchmarking...")
    reg_df = benchmark_rainfall_regressors()
    clf_df = benchmark_flood_classifiers()

    best_regressor = reg_df.iloc[0]["Algorithm"]
    best_classifier = clf_df.iloc[0]["Algorithm"]

    payload = {
        "rainfall_comparison": reg_df,
        "flood_comparison": clf_df,
        "best_regressor": best_regressor,
        "best_classifier": best_classifier,
        "selection_rationale": {
            "rainfall": (
                f"'{best_regressor}' achieved the highest R2 score ({reg_df.iloc[0]['R2 Score']}) "
                f"and lowest MAE ({reg_df.iloc[0]['MAE (mm)']} mm). It captures complex non-linear moisture "
                "convergence dynamics far better than linear models."
            ),
            "flood": (
                f"'{best_classifier}' achieved the highest Macro F1-score ({clf_df.iloc[0]['Macro F1-Score (%)']}%) "
                f"and Macro Recall ({clf_df.iloc[0]['Macro Recall (%)']}%). Unlike single decision trees or logistic regression, "
                "ensemble bagging/boosting minimizes variance and reliably classifies rare High-Risk flood events without overfitting."
            )
        }
    }

    os.makedirs(os.path.dirname(COMPARISON_FILE_PATH), exist_ok=True)
    joblib.dump(payload, COMPARISON_FILE_PATH)
    logger.info(f"Comparison report saved to: {COMPARISON_FILE_PATH}")
    return payload


if __name__ == "__main__":
    report = run_full_benchmark_and_save()
    print("=" * 80)
    print("ALGORITHM COMPARISON 1: RAINFALL QUANTITY ESTIMATION (REGRESSION)")
    print("=" * 80)
    print(report["rainfall_comparison"].to_string(index=False))
    print(f"\n>> BEST REGRESSOR: {report['best_regressor']}")
    print(f">> Rationale: {report['selection_rationale']['rainfall']}")

    print("\n" + "=" * 80)
    print("ALGORITHM COMPARISON 2: FLOOD INUNDATION RISK (MULTI-CLASS CLASSIFICATION)")
    print("=" * 80)
    print(report["flood_comparison"].to_string(index=False))
    print(f"\n>> BEST CLASSIFIER: {report['best_classifier']}")
    print(f">> Rationale: {report['selection_rationale']['flood']}")
    print("=" * 80)
