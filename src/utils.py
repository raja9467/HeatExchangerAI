"""
utils.py
--------
Utility functions shared across the AI-Based Heat Exchanger Predictive
Maintenance project.

Author: AI-HeatX Team
"""

from __future__ import annotations

import os
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"

for _d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

def get_logger(name: str = "HeatExchangerAI") -> logging.Logger:
    """Return a configured logger.

    Args:
        name: Logger name.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = get_logger()

# ──────────────────────────────────────────────────────────────────────────────
# Feature definitions
# ──────────────────────────────────────────────────────────────────────────────

FEATURE_COLS: list[str] = [
    "Hot_Inlet_Temperature_C",
    "Cold_Inlet_Temperature_C",
    "Hot_Mass_Flow_kg_hr",
    "Cold_Mass_Flow_kg_hr",
    "Hot_Pressure_bar",
    "Cold_Pressure_bar",
    "Heat_Duty_kW",
    "Overall_U_W_m2K",
    "LMTD_C",
    "FMTD_C",
    "DeltaP_Hot_bar",
    "DeltaP_Cold_bar",
    "Clean_Area_m2",
    "Dirty_Area_m2",
    "Heat_Exchanger_Effectiveness",
]

TARGET_COL: str = "Fouling_Factor_Rf"

DERIVED_COLS: list[str] = [
    "Equipment_Health_percent",
    "Fouling_Severity",
    "Maintenance_Status",
    "Cleaning_Recommendation",
    "Remaining_Useful_Life_days",
]

CATEGORICAL_COLS: list[str] = [
    "Fouling_Severity",
    "Maintenance_Status",
    "Cleaning_Recommendation",
]

# ──────────────────────────────────────────────────────────────────────────────
# Fouling business logic
# ──────────────────────────────────────────────────────────────────────────────

FOULING_THRESHOLDS: dict[str, float] = {
    "low": 0.0005,
    "medium": 0.0009,
    "high": 0.0013,
}


def classify_fouling_severity(rf: float) -> str:
    """Map a fouling factor to a severity label.

    Args:
        rf: Fouling factor Rf (m²·K/W).

    Returns:
        str: Severity label – 'Low', 'Medium', 'High', or 'Critical'.
    """
    if rf < FOULING_THRESHOLDS["low"]:
        return "Low"
    elif rf < FOULING_THRESHOLDS["medium"]:
        return "Medium"
    elif rf < FOULING_THRESHOLDS["high"]:
        return "High"
    else:
        return "Critical"


def get_maintenance_status(severity: str) -> str:
    """Return maintenance status based on severity.

    Args:
        severity: Fouling severity string.

    Returns:
        str: Maintenance status recommendation.
    """
    mapping = {
        "Low": "Healthy",
        "Medium": "Monitor",
        "High": "Schedule Cleaning",
        "Critical": "Immediate Maintenance",
    }
    return mapping.get(severity, "Unknown")


def get_cleaning_recommendation(severity: str) -> str:
    """Return cleaning recommendation based on severity.

    Args:
        severity: Fouling severity string.

    Returns:
        str: Cleaning recommendation.
    """
    mapping = {
        "Low": "No Action",
        "Medium": "Inspect",
        "High": "Plan Cleaning",
        "Critical": "Immediate Cleaning",
    }
    return mapping.get(severity, "Unknown")


def compute_equipment_health(rf: float) -> float:
    """Compute equipment health percentage from fouling factor.

    Health = 100 * (1 - rf / rf_max) clipped to [0, 100].

    Args:
        rf: Fouling factor Rf.

    Returns:
        float: Equipment health in percentage [0, 100].
    """
    rf_max = 0.002  # engineering upper bound
    health = 100.0 * (1.0 - rf / rf_max)
    return float(np.clip(health, 0.0, 100.0))


def compute_rul(health: float) -> int:
    """Estimate Remaining Useful Life in days from equipment health.

    Linear mapping: health 100 → 200 days, health 0 → 0 days.

    Args:
        health: Equipment health percentage.

    Returns:
        int: RUL in days.
    """
    return int(np.clip(health * 2.0, 0, 200))


def derive_outputs(rf: float) -> dict[str, Any]:
    """Derive all secondary outputs from a predicted fouling factor.

    Args:
        rf: Predicted fouling factor.

    Returns:
        dict: Dictionary with health, severity, status, recommendation, rul.
    """
    severity = classify_fouling_severity(rf)
    health = compute_equipment_health(rf)
    rul = compute_rul(health)
    return {
        "Fouling_Factor_Rf": round(rf, 7),
        "Equipment_Health_percent": round(health, 2),
        "Fouling_Severity": severity,
        "Maintenance_Status": get_maintenance_status(severity),
        "Cleaning_Recommendation": get_cleaning_recommendation(severity),
        "Remaining_Useful_Life_days": rul,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Color theming for Streamlit
# ──────────────────────────────────────────────────────────────────────────────

SEVERITY_COLORS: dict[str, str] = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#f97316",
    "Critical": "#ef4444",
}

HEALTH_GRADIENT: list[tuple[float, str]] = [
    (0.0, "#ef4444"),
    (0.4, "#f97316"),
    (0.6, "#f59e0b"),
    (0.8, "#22c55e"),
    (1.0, "#16a34a"),
]


def health_color(health: float) -> str:
    """Return a hex colour matching equipment health level.

    Args:
        health: Equipment health percentage (0–100).

    Returns:
        str: Hex colour string.
    """
    if health >= 90:
        return "#22c55e"
    elif health >= 75:
        return "#84cc16"
    elif health >= 60:
        return "#f59e0b"
    elif health >= 45:
        return "#f97316"
    else:
        return "#ef4444"


# ──────────────────────────────────────────────────────────────────────────────
# Misc helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_json(data: dict, path: Path) -> None:
    """Save a dictionary as JSON.

    Args:
        data: Dictionary to serialise.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("Saved JSON → %s", path)


def load_json(path: Path) -> dict:
    """Load a JSON file.

    Args:
        path: Source file path.

    Returns:
        dict: Parsed JSON content.
    """
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def format_metric(value: float, decimals: int = 4) -> str:
    """Format a numeric metric for display.

    Args:
        value: Numeric value.
        decimals: Decimal places.

    Returns:
        str: Formatted string.
    """
    return f"{value:.{decimals}f}"
