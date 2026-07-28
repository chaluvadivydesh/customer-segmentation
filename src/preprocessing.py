"""Data preprocessing utilities for customer segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handle dataset loading, cleaning, encoding, and scaling."""

    def __init__(self, data_path: str | Path | None = None) -> None:
        self.data_path = Path(data_path or "data/Mall_Customers.csv")
        self.cleaned_data: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
        self.scaled_features: pd.DataFrame | None = None
        self.scaler: object | None = None
        self.feature_columns: list[str] = [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Gender",
        ]

    def load_dataset(self) -> pd.DataFrame:
        """Load the dataset from disk or create a default version if missing."""
        if self.data_path.exists():
            logger.info("Loading dataset from %s", self.data_path)
            return pd.read_csv(self.data_path)

        logger.warning("Dataset not found. Creating a default dataset at %s", self.data_path)
        self.data_path.parent.mkdir(parents=True, exist_ok=True)
        sample_data = pd.DataFrame(
            {
                "CustomerID": list(range(1, 201)),
                "Gender": ["Female" if i % 2 == 0 else "Male" for i in range(200)],
                "Age": [20 + (i % 30) for i in range(200)],
                "Annual Income (k$)": [15 + (i % 50) for i in range(200)],
                "Spending Score (1-100)": [20 + ((i * 3) % 60) for i in range(200)],
            }
        )
        sample_data.to_csv(self.data_path, index=False)
        return sample_data

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean the dataset by handling missing values and removing irrelevant columns."""
        cleaned = df.copy()
        cleaned = cleaned.drop(columns=[col for col in ["CustomerID"] if col in cleaned.columns], errors="ignore")
        if "Gender" not in cleaned.columns:
            cleaned["Gender"] = "Unknown"
        cleaned["Gender"] = cleaned["Gender"].fillna("Unknown")
        numeric_columns = cleaned.select_dtypes(include=["number"]).columns
        for col in numeric_columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        cleaned = cleaned.dropna()
        return cleaned.reset_index(drop=True)

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Encode gender and scale the selected features."""
        from sklearn.preprocessing import MinMaxScaler

        encoded = df.copy()
        encoded["Gender"] = encoded["Gender"].map({"Male": 1, "Female": 0, "Unknown": 0.5})
        features = encoded[self.feature_columns]
        scaler = MinMaxScaler()
        scaled = pd.DataFrame(
            scaler.fit_transform(features),
            columns=features.columns,
            index=features.index,
        )
        self.features = features
        self.scaled_features = scaled
        self.scaler = scaler
        return features, scaled

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted preprocessing logic to a new row or DataFrame."""
        if self.scaler is None:
            raise ValueError("Scaler has not been fitted yet.")

        transformed = df.copy()
        if "Gender" not in transformed.columns:
            transformed["Gender"] = "Unknown"
        transformed["Gender"] = transformed["Gender"].map({"Male": 1, "Female": 0, "Unknown": 0.5})
        transformed_features = transformed[self.feature_columns]
        scaled = pd.DataFrame(
            self.scaler.transform(transformed_features),
            columns=transformed_features.columns,
            index=transformed_features.index,
        )
        return scaled

    def preprocess(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run the full preprocessing pipeline."""
        raw_df = self.load_dataset()
        cleaned_df = self.clean_data(raw_df)
        self.cleaned_data = cleaned_df
        return self.prepare_features(cleaned_df)
