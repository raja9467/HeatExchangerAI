"""
predict.py
----------
Inference engine: single-sample and batch prediction.

Author: AI-HeatX Team
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
import joblib

from utils import (
    FEATURE_COLS,
    MODELS_DIR,
    derive_outputs,
    logger,
)
from preprocessing import Preprocessor


# ──────────────────────────────────────────────────────────────────────────────
# Predictor class
# ──────────────────────────────────────────────────────────────────────────────

class Predictor:
    """Runs inference using the saved best model and scaler.

    Attributes:
        model: Loaded scikit-learn / XGBoost estimator.
        preprocessor (Preprocessor): Preprocessing pipeline with fitted scaler.
        feature_names (list[str]): Feature columns expected by the model.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        scaler_path: Optional[Path] = None,
        feature_names: Optional[list[str]] = None,
    ) -> None:
        self.model_path = model_path or MODELS_DIR / "trained_model.pkl"
        self.scaler_path = scaler_path or MODELS_DIR / "scaler.pkl"
        self.model = None
        self.preprocessor: Preprocessor = Preprocessor()
        self.feature_names: list[str] = feature_names or []

    # ──────────────────────────────────────────────────────────────────────────
    # Load
    # ──────────────────────────────────────────────────────────────────────────

    def load(self) -> "Predictor":
        """Load model and scaler from disk.

        Returns:
            Predictor: Self (fluent interface).

        Raises:
            FileNotFoundError: If model or scaler files are missing.
        """
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        if not self.scaler_path.exists():
            raise FileNotFoundError(f"Scaler not found: {self.scaler_path}")

        self.model = joblib.load(self.model_path)
        self.preprocessor.load_scaler(self.scaler_path)
        logger.info("Model loaded ← %s", self.model_path)
        return self

    # ──────────────────────────────────────────────────────────────────────────
    # Feature preparation helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replicate feature engineering for inference data.

        Args:
            df: DataFrame with raw FEATURE_COLS.

        Returns:
            pd.DataFrame: DataFrame with engineered columns appended.
        """
        df = df.copy()
        df["Temp_Difference_C"] = (
            df["Hot_Inlet_Temperature_C"] - df["Cold_Inlet_Temperature_C"]
        )
        df["Mass_Flow_Ratio"] = df["Hot_Mass_Flow_kg_hr"] / (
            df["Cold_Mass_Flow_kg_hr"] + 1e-9
        )
        df["Pressure_Drop_Total_bar"] = df["DeltaP_Hot_bar"] + df["DeltaP_Cold_bar"]
        df["Area_Fouling_Ratio"] = df["Dirty_Area_m2"] / (df["Clean_Area_m2"] + 1e-9)
        denom = df["Overall_U_W_m2K"] * df["Clean_Area_m2"] * df["LMTD_C"] + 1e-9
        df["NTU"] = df["Heat_Duty_kW"] * 1000.0 / denom
        df["Thermal_Efficiency_Index"] = df["Heat_Exchanger_Effectiveness"] * (
            1.0 - (df["Area_Fouling_Ratio"] - 1.0).clip(lower=0.0)
        )
        return df

    def _prepare_X(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare and scale feature matrix for inference.

        Args:
            df: DataFrame with raw feature columns.

        Returns:
            np.ndarray: Scaled feature matrix.
        """
        df = self._add_engineered_features(df)
        cols = self.feature_names if self.feature_names else FEATURE_COLS
        available = [c for c in cols if c in df.columns]
        X = df[available].values.astype(np.float64)
        return self.preprocessor.transform(X)

    # ──────────────────────────────────────────────────────────────────────────
    # Single prediction
    # ──────────────────────────────────────────────────────────────────────────

    def predict_single(self, input_dict: dict[str, float]) -> dict[str, Any]:
        """Predict fouling factor and derived metrics for one sample.

        Args:
            input_dict: Mapping of feature name → value.

        Returns:
            dict: Full prediction result with all derived outputs.
        """
        df_in = pd.DataFrame([input_dict])
        X_scaled = self._prepare_X(df_in)
        rf = float(self.model.predict(X_scaled)[0])
        rf = max(rf, 0.0)  # physical lower bound
        result = derive_outputs(rf)
        logger.info("Single prediction: Rf=%.7f | Health=%.1f%%", rf, result["Equipment_Health_percent"])
        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Batch prediction
    # ──────────────────────────────────────────────────────────────────────────

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict fouling factor and derived metrics for a batch DataFrame.

        Args:
            df: DataFrame with raw feature columns (must include FEATURE_COLS).

        Returns:
            pd.DataFrame: Input DataFrame with prediction columns appended.
        """
        X_scaled = self._prepare_X(df)
        rf_values = self.model.predict(X_scaled).clip(min=0.0)

        results = [derive_outputs(float(rf)) for rf in rf_values]
        results_df = pd.DataFrame(results)

        # Preserve original columns, append predictions
        out_df = df.copy().reset_index(drop=True)
        for col in results_df.columns:
            out_df[f"Predicted_{col}"] = results_df[col].values

        logger.info("Batch prediction: %d samples processed.", len(out_df))
        return out_df
