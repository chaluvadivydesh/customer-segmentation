"""Utility helpers for the customer segmentation project."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import pandas as pd

logger = logging.getLogger(__name__)


def configure_logging(log_file: str | Path | None = None) -> None:
    """Configure application logging."""
    log_path = Path(log_file or "app.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
    )


def build_feature_frame(payload: Dict[str, Any]) -> pd.DataFrame:
    """Build a single-row feature DataFrame from web-form input."""
    df = pd.DataFrame(
        [
            {
                "Gender": payload.get("gender", "Unknown"),
                "Age": float(payload.get("age", 0)),
                "Annual Income (k$)": float(payload.get("annual_income", 0)),
                "Spending Score (1-100)": float(payload.get("spending_score", 0)),
            }
        ]
    )
    return df


def validate_payload(payload: Dict[str, Any]) -> tuple[bool, str]:
    """Validate the incoming prediction payload."""
    if not payload.get("gender"):
        return False, "Gender is required."

    try:
        age = float(payload.get("age", 0))
        income = float(payload.get("annual_income", 0))
        spending = float(payload.get("spending_score", 0))
    except (TypeError, ValueError):
        return False, "Age, annual income, and spending score must be numeric."

    if not 0 <= age <= 100:
        return False, "Age must be between 0 and 100."
    if not 0 <= income <= 200:
        return False, "Annual income must be between 0 and 200."
    if not 0 <= spending <= 100:
        return False, "Spending score must be between 0 and 100."

    return True, ""
