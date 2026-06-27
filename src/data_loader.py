"""
data_loader.py
--------------
Responsible for loading, caching, and validating the heat exchanger dataset.

Author: AI-HeatX Team
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from utils import (
    DATA_DIR,
    FEATURE_COLS,
    TARGET_COL,
    DERIVED_COLS,
    logger,
)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """Loads and validates the heat exchanger dataset.

    Attributes:
        csv_path (Path): Path to the CSV file.
        _df (pd.DataFrame | None): Cached DataFrame.
    """

    def __init__(self, csv_path: Optional[Path] = None) -> None:
        self.csv_path: Path = csv_path or DATA_DIR / "dataset.csv"
        self._df: Optional[pd.DataFrame] = None

    # ──────────────────────────────────────────────────────────────────────────
    # Core loader
    # ──────────────────────────────────────────────────────────────────────────

    def load(self, force_reload: bool = False) -> pd.DataFrame:
        """Load dataset from CSV.

        Args:
            force_reload: Force reloading from disk even if cached.

        Returns:
            pd.DataFrame: Loaded dataset.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
        """
        if self._df is not None and not force_reload:
            return self._df

        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.csv_path}")

        logger.info("Loading dataset from %s …", self.csv_path)
        df = pd.read_csv(self.csv_path)
        logger.info("Loaded %d rows × %d columns", *df.shape)

        self._df = df
        return df

    # ──────────────────────────────────────────────────────────────────────────
    # Validation helpers
    # ──────────────────────────────────────────────────────────────────────────

    def validate(self, df: pd.DataFrame) -> dict:
        """Run basic validation checks on the DataFrame.

        Args:
            df: DataFrame to validate.

        Returns:
            dict: Validation report with keys 'missing', 'duplicates', 'dtypes'.
        """
        report: dict = {
            "shape": df.shape,
            "missing": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "duplicates": int(df.duplicated().sum()),
            "dtypes": df.dtypes.astype(str).to_dict(),
        }
        logger.info(
            "Validation → missing=%d cols with nulls | duplicates=%d",
            sum(v > 0 for v in report["missing"].values()),
            report["duplicates"],
        )
        return report

    # ──────────────────────────────────────────────────────────────────────────
    # Summary statistics
    # ──────────────────────────────────────────────────────────────────────────

    def summary_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return extended descriptive statistics.

        Args:
            df: Input DataFrame.

        Returns:
            pd.DataFrame: Summary statistics table.
        """
        numeric = df.select_dtypes(include="number")
        desc = numeric.describe().T
        desc["skewness"] = numeric.skew()
        desc["kurtosis"] = numeric.kurtosis()
        return desc.round(4)

    # ──────────────────────────────────────────────────────────────────────────
    # Feature / target split
    # ──────────────────────────────────────────────────────────────────────────

    def get_features_target(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Return feature matrix X and target series y.

        Only columns that exist in df are selected.

        Args:
            df: Input DataFrame.

        Returns:
            tuple[pd.DataFrame, pd.Series]: (X, y)
        """
        available_features = [c for c in FEATURE_COLS if c in df.columns]
        X = df[available_features].copy()
        y = df[TARGET_COL].copy()
        return X, y

    # ──────────────────────────────────────────────────────────────────────────
    # Convenience property
    # ──────────────────────────────────────────────────────────────────────────

    @property
    def df(self) -> pd.DataFrame:
        """Return cached DataFrame, loading if necessary.

        Returns:
            pd.DataFrame: Dataset.
        """
        if self._df is None:
            self._df = self.load()
        return self._df


def load_dataset(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Convenience function – load dataset and return DataFrame.

    Args:
        csv_path: Optional override path.

    Returns:
        pd.DataFrame: Dataset.
    """
    return DataLoader(csv_path).load()
