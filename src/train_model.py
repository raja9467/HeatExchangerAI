"""
train_model.py
--------------
Model training: fits 7 regression algorithms, selects the best, and saves it.

Author: AI-HeatX Team
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

from utils import MODELS_DIR, logger, save_json


# ──────────────────────────────────────────────────────────────────────────────
# Model registry
# ──────────────────────────────────────────────────────────────────────────────

def _build_models() -> dict:
    """Return a dictionary of {name: estimator} for all candidate models.

    Returns:
        dict: Model registry.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=12, random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=15, n_jobs=-1, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        ),
        "SVR": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.001),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200, max_depth=15, n_jobs=-1, random_state=42
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# ModelTrainer class
# ──────────────────────────────────────────────────────────────────────────────

class ModelTrainer:
    """Trains, evaluates, and selects the best regression model.

    Attributes:
        results (dict): Per-model evaluation metrics.
        best_name (str): Name of the best model.
        best_model: Fitted best estimator.
        feature_names (list[str]): Feature columns used for training.
    """

    def __init__(self) -> None:
        self.results: dict = {}
        self.best_name: str = ""
        self.best_model = None
        self.feature_names: list[str] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Training
    # ──────────────────────────────────────────────────────────────────────────

    def train_all(
        self,
        X_train: np.ndarray,
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[list[str]] = None,
        cv: int = 5,
    ) -> dict:
        """Train all models, evaluate, and select the best by R².

        Args:
            X_train: Scaled training features.
            X_test: Scaled test features.
            y_train: Training target values.
            y_test: Test target values.
            feature_names: List of feature names for interpretability.
            cv: Number of cross-validation folds.

        Returns:
            dict: Dictionary with model names as keys and metric dicts as values.
        """
        if feature_names:
            self.feature_names = feature_names

        models = _build_models()
        results: dict = {}

        for name, model in models.items():
            logger.info("Training: %s …", name)
            t_start = time.perf_counter()
            model.fit(X_train, y_train)
            train_time = time.perf_counter() - t_start

            # Predict
            t_pred = time.perf_counter()
            y_pred = model.predict(X_test)
            pred_time = time.perf_counter() - t_pred

            # Metrics
            r2 = r2_score(y_test, y_pred)
            rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
            mae = float(mean_absolute_error(y_test, y_pred))
            mse = float(mean_squared_error(y_test, y_pred))

            # CV (5-fold on training data)
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1
            )

            results[name] = {
                "model": model,
                "R2": round(r2, 6),
                "RMSE": round(rmse, 8),
                "MAE": round(mae, 8),
                "MSE": round(mse, 10),
                "CV_R2_Mean": round(float(cv_scores.mean()), 6),
                "CV_R2_Std": round(float(cv_scores.std()), 6),
                "Train_Time_s": round(train_time, 4),
                "Pred_Time_ms": round(pred_time * 1000, 4),
                "y_pred": y_pred,
            }
            logger.info(
                "  %s → R²=%.4f | RMSE=%.6f | CV_R²=%.4f",
                name, r2, rmse, cv_scores.mean()
            )

        # Select best by R²
        self.results = results
        self.best_name = max(results, key=lambda n: results[n]["R2"])
        self.best_model = results[self.best_name]["model"]
        logger.info("Best model: %s (R²=%.4f)", self.best_name, results[self.best_name]["R2"])

        return results

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def save_best_model(self, path: Optional[Path] = None) -> Path:
        """Save the best model to disk via joblib.

        Args:
            path: Override save path; defaults to models/trained_model.pkl.

        Returns:
            Path: Path where model was saved.
        """
        if self.best_model is None:
            raise RuntimeError("No model trained yet. Call train_all() first.")
        save_path = path or MODELS_DIR / "trained_model.pkl"
        joblib.dump(self.best_model, save_path)
        logger.info("Best model (%s) saved → %s", self.best_name, save_path)
        return save_path

    def save_results_json(self, path: Optional[Path] = None) -> None:
        """Persist evaluation results (without model objects) as JSON.

        Args:
            path: Override save path.
        """
        serialisable = {}
        for name, info in self.results.items():
            serialisable[name] = {
                k: v
                for k, v in info.items()
                if k not in ("model", "y_pred")
            }
        save_path = path or MODELS_DIR / "results.json"
        save_json(serialisable, save_path)

    # ──────────────────────────────────────────────────────────────────────────
    # Results table
    # ──────────────────────────────────────────────────────────────────────────

    def results_dataframe(self) -> pd.DataFrame:
        """Return evaluation results as a tidy DataFrame (no model objects).

        Returns:
            pd.DataFrame: Comparison table sorted by R² descending.
        """
        rows = []
        for name, info in self.results.items():
            rows.append({
                "Model": name,
                "R²": info["R2"],
                "RMSE": info["RMSE"],
                "MAE": info["MAE"],
                "MSE": info["MSE"],
                "CV R² Mean": info["CV_R2_Mean"],
                "CV R² Std": info["CV_R2_Std"],
                "Train Time (s)": info["Train_Time_s"],
                "Pred Time (ms)": info["Pred_Time_ms"],
                "Best": "✅" if name == self.best_name else "",
            })
        return pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
