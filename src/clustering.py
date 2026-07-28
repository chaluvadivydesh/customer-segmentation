"""Clustering utilities for customer segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


class CustomerClusterer:
    """Train and evaluate K-Means clustering models."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or "model/kmeans_model.pkl")
        self.model: KMeans | None = None
        self.cluster_labels: np.ndarray | None = None
        self.inertia_values: list[float] = []
        self.silhouette_scores: list[float] = []
        self.scaler: object | None = None

    def find_optimal_clusters(self, scaled_features: pd.DataFrame, max_clusters: int = 10) -> Tuple[list[float], list[float]]:
        """Evaluate inertia and silhouette scores for a range of clusters."""
        inertias: list[float] = []
        sil_scores: list[float] = []

        for n_clusters in range(2, max_clusters + 1):
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = model.fit_predict(scaled_features)
            inertias.append(model.inertia_)
            sil_scores.append(silhouette_score(scaled_features, labels))

        self.inertia_values = inertias
        self.silhouette_scores = sil_scores
        return inertias, sil_scores

    def train_model(self, scaled_features: pd.DataFrame, n_clusters: int = 4, scaler: object | None = None) -> KMeans:
        """Train the K-Means model and save it to disk."""
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = self.model.fit_predict(scaled_features)
        self.scaler = scaler
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": self.model, "scaler": self.scaler}
        joblib.dump(payload, self.model_path)
        logger.info("Model saved to %s", self.model_path)
        return self.model

    def load_model(self) -> KMeans:
        """Load a persisted model from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        payload = joblib.load(self.model_path)
        if isinstance(payload, dict):
            self.model = payload.get("model")
            self.scaler = payload.get("scaler")
        else:
            self.model = payload
        return self.model

    def predict_segment(self, features: pd.DataFrame) -> np.ndarray:
        """Return predicted cluster labels for new data."""
        if self.model is None:
            self.load_model()
        if self.scaler is not None:
            transformed = self.scaler.transform(features)
            return self.model.predict(transformed)
        return self.model.predict(features)

    def get_cluster_insights(self, data: pd.DataFrame, labels: np.ndarray) -> Dict[int, Dict[str, str]]:
        """Generate human-readable descriptions for each cluster."""
        insights: Dict[int, Dict[str, str]] = {}
        for cluster_id in sorted(set(labels)):
            subset = data[labels == cluster_id]
            avg_income = subset["Annual Income (k$)"].mean()
            avg_spending = subset["Spending Score (1-100)"].mean()
            avg_age = subset["Age"].mean()

            if avg_income >= 70 and avg_spending >= 70:
                desc = "High-income customers with very high spending behavior."
                recommendation = "Offer premium products and exclusive loyalty perks."
                strategy = "Focus on premium membership and VIP campaigns."
            elif avg_income >= 50 and avg_spending >= 50:
                desc = "Comfortably well-off customers with strong spending interest."
                recommendation = "Provide curated bundles and upsell options."
                strategy = "Use targeted cross-sell and personalized offers."
            elif avg_income >= 30 and avg_spending >= 30:
                desc = "Moderate-income customers with steady engagement."
                recommendation = "Introduce loyalty rewards and retention programs."
                strategy = "Encourage repeat purchases with reminder campaigns."
            else:
                desc = "Budget-conscious customers with lower buying activity."
                recommendation = "Offer value packs and entry-level promotions."
                strategy = "Use discount-driven acquisition and reactivation campaigns."

            insights[int(cluster_id)] = {
                "description": desc,
                "recommendation": recommendation,
                "strategy": strategy,
                "avg_age": f"{avg_age:.1f}",
                "avg_income": f"{avg_income:.1f}",
                "avg_spending": f"{avg_spending:.1f}",
            }
        return insights
