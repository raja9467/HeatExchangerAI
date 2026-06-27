"""
evaluate.py
-----------
Model evaluation: residual plots, feature importance, and SHAP explainability.

Author: AI-HeatX Team
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

from sklearn.inspection import permutation_importance

from utils import FIGURES_DIR, logger

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
# Plotting theme
# ──────────────────────────────────────────────────────────────────────────────

DARK_BG = "#0f172a"
CARD_BG = "#1e293b"
ACCENT = "#38bdf8"
TEXT_COLOR = "#e2e8f0"
GRID_COLOR = "#334155"

plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor": CARD_BG,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "grid.alpha": 0.4,
    "font.family": "sans-serif",
    "font.size": 11,
})


# ──────────────────────────────────────────────────────────────────────────────
# Evaluator class
# ──────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """Generates evaluation plots and SHAP explanations.

    Attributes:
        figures_dir (Path): Output directory for saved figures.
    """

    def __init__(self, figures_dir: Optional[Path] = None) -> None:
        self.figures_dir: Path = figures_dir or FIGURES_DIR

    def _save(self, fig: plt.Figure, name: str) -> Path:
        """Save figure to disk.

        Args:
            fig: Matplotlib figure.
            name: Filename without extension.

        Returns:
            Path: Saved file path.
        """
        path = self.figures_dir / f"{name}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=DARK_BG)
        plt.close(fig)
        logger.info("Saved figure: %s", path)
        return path

    # ──────────────────────────────────────────────────────────────────────────
    # Residual / predicted-vs-actual
    # ──────────────────────────────────────────────────────────────────────────

    def plot_predicted_vs_actual(
        self, y_test: np.ndarray, y_pred: np.ndarray, model_name: str = ""
    ) -> plt.Figure:
        """Scatter plot of predicted vs actual fouling factor.

        Args:
            y_test: Actual target values.
            y_pred: Predicted target values.
            model_name: Label for the title.

        Returns:
            plt.Figure: Matplotlib figure.
        """
        fig, ax = plt.subplots(figsize=(7, 6), facecolor=DARK_BG)
        ax.scatter(y_test, y_pred, alpha=0.4, color=ACCENT, s=15, edgecolors="none")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", lw=2, label="Perfect fit")
        ax.set_xlabel("Actual Fouling Factor Rf")
        ax.set_ylabel("Predicted Fouling Factor Rf")
        ax.set_title(f"Predicted vs Actual — {model_name}", fontsize=13, color=TEXT_COLOR)
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self._save(fig, f"pred_vs_actual_{model_name.replace(' ', '_').lower()}")
        return fig

    def plot_residuals(
        self, y_test: np.ndarray, y_pred: np.ndarray, model_name: str = ""
    ) -> plt.Figure:
        """Residual plot (residuals vs predicted).

        Args:
            y_test: Actual target values.
            y_pred: Predicted target values.
            model_name: Label for the title.

        Returns:
            plt.Figure: Matplotlib figure.
        """
        residuals = y_test - y_pred
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=DARK_BG)

        # Residuals vs predicted
        axes[0].scatter(y_pred, residuals, alpha=0.35, color="#f97316", s=12, edgecolors="none")
        axes[0].axhline(0, color="white", lw=1.5, linestyle="--")
        axes[0].set_xlabel("Predicted")
        axes[0].set_ylabel("Residuals")
        axes[0].set_title("Residuals vs Predicted", color=TEXT_COLOR)
        axes[0].grid(True, alpha=0.3)

        # Residual histogram
        axes[1].hist(residuals, bins=50, color=ACCENT, alpha=0.75, edgecolor=DARK_BG)
        axes[1].axvline(0, color="white", lw=1.5, linestyle="--")
        axes[1].set_xlabel("Residual Value")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Residual Distribution", color=TEXT_COLOR)
        axes[1].grid(True, alpha=0.3)

        fig.suptitle(f"Residual Analysis — {model_name}", fontsize=13, color=TEXT_COLOR)
        fig.tight_layout()
        self._save(fig, f"residuals_{model_name.replace(' ', '_').lower()}")
        return fig

    # ──────────────────────────────────────────────────────────────────────────
    # Feature importance
    # ──────────────────────────────────────────────────────────────────────────

    def plot_feature_importance(
        self,
        model,
        feature_names: list[str],
        model_name: str = "",
        top_n: int = 20,
    ) -> Optional[plt.Figure]:
        """Bar chart of model-native feature importances.

        Only available for tree-based models with `feature_importances_`.

        Args:
            model: Fitted estimator.
            feature_names: List of feature names.
            model_name: Label for the title.
            top_n: Number of top features to show.

        Returns:
            plt.Figure | None: Figure or None if not applicable.
        """
        if not hasattr(model, "feature_importances_"):
            logger.warning("Model %s has no feature_importances_.", model_name)
            return None

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        names = [feature_names[i] for i in indices]
        vals = importances[indices]

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK_BG)
        colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(names)))
        bars = ax.barh(names[::-1], vals[::-1], color=colors[::-1])
        ax.set_xlabel("Importance Score")
        ax.set_title(f"Feature Importance — {model_name}", color=TEXT_COLOR, fontsize=13)
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        self._save(fig, f"feature_importance_{model_name.replace(' ', '_').lower()}")
        return fig

    def plot_permutation_importance(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str],
        model_name: str = "",
        top_n: int = 20,
    ) -> plt.Figure:
        """Permutation importance bar chart.

        Args:
            model: Fitted estimator.
            X_test: Scaled test features.
            y_test: Test target values.
            feature_names: Feature names.
            model_name: Label for the title.
            top_n: Top features to show.

        Returns:
            plt.Figure: Matplotlib figure.
        """
        result = permutation_importance(
            model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        sorted_idx = result.importances_mean.argsort()[::-1][:top_n]
        names = [feature_names[i] for i in sorted_idx]
        means = result.importances_mean[sorted_idx]
        stds = result.importances_std[sorted_idx]

        fig, ax = plt.subplots(figsize=(10, 6), facecolor=DARK_BG)
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
        ax.barh(
            names[::-1], means[::-1], xerr=stds[::-1],
            color=colors[::-1], alpha=0.85, capsize=3
        )
        ax.set_xlabel("Decrease in R² Score")
        ax.set_title(f"Permutation Importance — {model_name}", color=TEXT_COLOR, fontsize=13)
        ax.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
        self._save(fig, f"perm_importance_{model_name.replace(' ', '_').lower()}")
        return fig

    # ──────────────────────────────────────────────────────────────────────────
    # SHAP
    # ──────────────────────────────────────────────────────────────────────────

    def plot_shap(
        self,
        model,
        X_test: np.ndarray,
        feature_names: list[str],
        model_name: str = "",
        max_samples: int = 500,
    ) -> Optional[plt.Figure]:
        """Generate SHAP summary beeswarm plot.

        Args:
            model: Fitted estimator.
            X_test: Scaled test features.
            feature_names: Feature names.
            model_name: Label for the title.
            max_samples: Cap on number of SHAP samples for speed.

        Returns:
            plt.Figure | None: Figure or None if SHAP failed.
        """
        try:
            import shap

            X_sample = X_test[:max_samples]
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            except Exception:
                explainer = shap.KernelExplainer(
                    model.predict, shap.sample(X_sample, 50)
                )
                shap_values = explainer.shap_values(X_sample, nsamples=100)

            fig, ax = plt.subplots(figsize=(10, 7), facecolor=DARK_BG)
            shap.summary_plot(
                shap_values,
                X_sample,
                feature_names=feature_names,
                show=False,
                plot_type="dot",
            )
            plt.title(f"SHAP Summary — {model_name}", color=TEXT_COLOR, fontsize=13)
            fig = plt.gcf()
            fig.patch.set_facecolor(DARK_BG)
            self._save(fig, f"shap_{model_name.replace(' ', '_').lower()}")
            return fig
        except Exception as exc:
            logger.warning("SHAP plot failed: %s", exc)
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # Model comparison bar chart
    # ──────────────────────────────────────────────────────────────────────────

    def plot_model_comparison(
        self, results_df: pd.DataFrame
    ) -> plt.Figure:
        """Side-by-side bar chart comparing all models on R² and RMSE.

        Args:
            results_df: DataFrame from ModelTrainer.results_dataframe().

        Returns:
            plt.Figure: Matplotlib figure.
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=DARK_BG)
        palette = plt.cm.plasma(np.linspace(0.15, 0.85, len(results_df)))

        # R²
        axes[0].barh(results_df["Model"], results_df["R²"], color=palette, alpha=0.88)
        axes[0].set_xlabel("R² Score")
        axes[0].set_title("Model Comparison — R²", color=TEXT_COLOR, fontsize=13)
        axes[0].grid(True, axis="x", alpha=0.3)
        axes[0].set_xlim(0, 1)

        # RMSE
        axes[1].barh(results_df["Model"], results_df["RMSE"], color=palette[::-1], alpha=0.88)
        axes[1].set_xlabel("RMSE")
        axes[1].set_title("Model Comparison — RMSE", color=TEXT_COLOR, fontsize=13)
        axes[1].grid(True, axis="x", alpha=0.3)

        fig.tight_layout()
        self._save(fig, "model_comparison")
        return fig
