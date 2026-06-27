"""
preprocessing.py
----------------
Data cleaning, feature engineering, encoding, and train/test splitting.

Author: AI-HeatX Team
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from utils import (
    FEATURE_COLS,
    TARGET_COL,
    CATEGORICAL_COLS,
    MODELS_DIR,
    logger,
)


# ──────────────────────────────────────────────────────────────────────────────
# Preprocessor class
# ──────────────────────────────────────────────────────────────────────────────

class Preprocessor:
    """Complete preprocessing pipeline for the heat exchanger dataset.

    Attributes:
        scaler (StandardScaler): Fitted feature scaler.
        feature_names (list[str]): Feature columns used after preprocessing.
        test_size (float): Fraction of data reserved for testing.
        random_state (int): Random seed.
    """

    def __init__(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> None:
        self.test_size = test_size
        self.random_state = random_state
        self.scaler: StandardScaler = StandardScaler()
        self.feature_names: list[str] = []

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Basic cleaning
    # ──────────────────────────────────────────────────────────────────────────

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates and handle missing values.

        Strategy:
        - Drop duplicate rows.
        - Fill numeric NaNs with column median.
        - Fill categorical NaNs with mode.

        Args:
            df: Raw DataFrame.

        Returns:
            pd.DataFrame: Cleaned DataFrame.
        """
        n_before = len(df)
        df = df.drop_duplicates()
        n_after = len(df)
        if n_before != n_after:
            logger.info("Removed %d duplicate rows.", n_before - n_after)

        # Fill numeric
        num_cols = df.select_dtypes(include="number").columns
        for col in num_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                logger.info("Filled NaNs in '%s' with median=%.4f", col, median_val)

        # Fill categorical
        cat_cols = df.select_dtypes(include="object").columns
        for col in cat_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0]
                df[col] = df[col].fillna(mode_val)
                logger.info("Filled NaNs in '%s' with mode='%s'", col, mode_val)

        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Feature engineering
    # ──────────────────────────────────────────────────────────────────────────

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived features from raw columns.

        New features:
        - Temp_Difference_C          : Hot inlet − Cold inlet
        - Mass_Flow_Ratio            : Hot flow / Cold flow
        - Pressure_Drop_Total_bar    : DeltaP_Hot + DeltaP_Cold
        - Area_Fouling_Ratio         : Dirty_Area / Clean_Area
        - NTU                        : Heat_Duty / (U × Clean_Area × LMTD)  [approx]
        - Thermal_Efficiency_Index   : Effectiveness × (1 − Area_Fouling_Ratio)

        Args:
            df: Cleaned DataFrame.

        Returns:
            pd.DataFrame: DataFrame with engineered features.
        """
        df = df.copy()

        df["Temp_Difference_C"] = (
            df["Hot_Inlet_Temperature_C"] - df["Cold_Inlet_Temperature_C"]
        )
        df["Mass_Flow_Ratio"] = df["Hot_Mass_Flow_kg_hr"] / (
            df["Cold_Mass_Flow_kg_hr"] + 1e-9
        )
        df["Pressure_Drop_Total_bar"] = (
            df["DeltaP_Hot_bar"] + df["DeltaP_Cold_bar"]
        )
        df["Area_Fouling_Ratio"] = df["Dirty_Area_m2"] / (
            df["Clean_Area_m2"] + 1e-9
        )
        # Approximate NTU
        denom = (
            df["Overall_U_W_m2K"] * df["Clean_Area_m2"] * df["LMTD_C"] + 1e-9
        )
        df["NTU"] = df["Heat_Duty_kW"] * 1000.0 / denom

        df["Thermal_Efficiency_Index"] = df["Heat_Exchanger_Effectiveness"] * (
            1.0 - (df["Area_Fouling_Ratio"] - 1.0).clip(lower=0.0)
        )

        logger.info("Engineered 6 new features.")
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Build feature list
    # ──────────────────────────────────────────────────────────────────────────

    def _get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """Return the ordered list of feature columns to use.

        Args:
            df: DataFrame after engineering.

        Returns:
            list[str]: Feature column names.
        """
        engineered = [
            "Temp_Difference_C",
            "Mass_Flow_Ratio",
            "Pressure_Drop_Total_bar",
            "Area_Fouling_Ratio",
            "NTU",
            "Thermal_Efficiency_Index",
        ]
        base = [c for c in FEATURE_COLS if c in df.columns]
        extra = [c for c in engineered if c in df.columns]
        return base + extra

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: Split and scale
    # ──────────────────────────────────────────────────────────────────────────

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.Series, pd.Series
    ]:
        """Full preprocessing pipeline: clean → engineer → scale → split.

        Args:
            df: Raw input DataFrame.

        Returns:
            tuple: (X_train_scaled, X_test_scaled, y_train, y_test,
                    X_train_raw, X_test_raw)
        """
        df = self.clean(df)
        df = self.engineer_features(df)

        feature_cols = self._get_feature_cols(df)
        self.feature_names = feature_cols

        X = df[feature_cols].values.astype(np.float64)
        y = df[TARGET_COL].values.astype(np.float64)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        logger.info(
            "Split: train=%d | test=%d | features=%d",
            len(y_train), len(y_test), len(feature_cols),
        )
        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale unseen feature matrix using fitted scaler.

        Args:
            X: Raw feature matrix.

        Returns:
            np.ndarray: Scaled feature matrix.
        """
        return self.scaler.transform(X)

    # ──────────────────────────────────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────────────────────────────────

    def save_scaler(self, path: Optional[Path] = None) -> Path:
        """Save the fitted scaler to disk.

        Args:
            path: Override save path; defaults to models/scaler.pkl.

        Returns:
            Path: Path where scaler was saved.
        """
        save_path = path or MODELS_DIR / "scaler.pkl"
        joblib.dump(self.scaler, save_path)
        logger.info("Scaler saved → %s", save_path)
        return save_path

    def load_scaler(self, path: Optional[Path] = None) -> None:
        """Load a persisted scaler from disk.

        Args:
            path: Override load path.
        """
        load_path = path or MODELS_DIR / "scaler.pkl"
        self.scaler = joblib.load(load_path)
        logger.info("Scaler loaded ← %s", load_path)
