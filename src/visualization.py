"""Visualization helpers for customer segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class Visualizer:
    """Create plots for EDA, clustering, and insights."""

    def __init__(self, output_dir: str | Path | None = None) -> None:
        self.output_dir = Path(output_dir or "outputs")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_plot(self, fig: plt.Figure, name: str) -> None:
        """Save a Matplotlib figure to disk."""
        path = self.output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def create_eda_plots(self, data: pd.DataFrame, labels: List[int] | None = None) -> Dict[str, Path]:
        """Create a set of professional EDA and clustering visualizations."""
        saved_files: Dict[str, Path] = {}
        sns.set_theme(style="whitegrid")

        corr = data.select_dtypes(include=["number"]).corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Heatmap")
        self.save_plot(fig, "correlation_heatmap.png")
        saved_files["correlation_heatmap"] = self.output_dir / "correlation_heatmap.png"

        numeric_cols = [col for col in data.columns if col != "Gender"]
        if len(numeric_cols) >= 2:
            pairplot = sns.pairplot(data[numeric_cols + (["Gender"] if "Gender" in data.columns else [])], hue="Gender" if "Gender" in data.columns else None, diag_kind="kde")
            pairplot.fig.suptitle("Pair Plot")
            pairplot.fig.savefig(self.output_dir / "pair_plot.png", dpi=300, bbox_inches="tight")
            plt.close(pairplot.fig)
            saved_files["pair_plot"] = self.output_dir / "pair_plot.png"

        hist_fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        data[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].hist(ax=axes, bins=15)
        hist_fig.suptitle("Distribution of Numeric Features")
        self.save_plot(hist_fig, "feature_distributions.png")
        saved_files["feature_distributions"] = self.output_dir / "feature_distributions.png"

        box_fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, col in zip(axes, ["Age", "Annual Income (k$)", "Spending Score (1-100)"]):
            sns.boxplot(y=data[col], ax=ax, color="lightblue")
            ax.set_title(col)
        self.save_plot(box_fig, "boxplots.png")
        saved_files["boxplots"] = self.output_dir / "boxplots.png"

        count_fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x=data["Gender"], ax=ax)
        ax.set_title("Gender Distribution")
        self.save_plot(count_fig, "gender_distribution.png")
        saved_files["gender_distribution"] = self.output_dir / "gender_distribution.png"

        if labels is not None:
            cluster_fig, ax = plt.subplots(figsize=(8, 6))
            scatter = ax.scatter(data["Annual Income (k$)"], data["Spending Score (1-100)"], c=labels, cmap="viridis", s=80)
            ax.set_title("Customer Clusters")
            ax.set_xlabel("Annual Income (k$)")
            ax.set_ylabel("Spending Score")
            plt.colorbar(scatter, ax=ax)
            self.save_plot(cluster_fig, "cluster_scatter.png")
            saved_files["cluster_scatter"] = self.output_dir / "cluster_scatter.png"

        return saved_files

    def create_elbow_and_silhouette(self, inertias: List[float], sil_scores: List[float]) -> Dict[str, Path]:
        """Create elbow and silhouette score visualizations."""
        saved_files: Dict[str, Path] = {}
        sns.set_theme(style="whitegrid")

        elbow_fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(2, len(inertias) + 2), inertias, marker="o")
        ax.set_title("Elbow Method")
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Inertia")
        self.save_plot(elbow_fig, "elbow_curve.png")
        saved_files["elbow_curve"] = self.output_dir / "elbow_curve.png"

        sil_fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(range(2, len(sil_scores) + 2), sil_scores, marker="o", color="green")
        ax.set_title("Silhouette Score")
        ax.set_xlabel("Number of Clusters")
        ax.set_ylabel("Silhouette Score")
        self.save_plot(sil_fig, "silhouette_score.png")
        saved_files["silhouette_score"] = self.output_dir / "silhouette_score.png"

        return saved_files

    def create_pca_plot(self, data: pd.DataFrame, labels: List[int]) -> Path:
        """Create a PCA-based visualization of clusters."""
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(data[["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender"]])
        pca = PCA(n_components=2)
        transformed = pca.fit_transform(scaled)

        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(transformed[:, 0], transformed[:, 1], c=labels, cmap="viridis", s=80)
        ax.set_title("PCA Cluster Plot")
        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        plt.colorbar(scatter, ax=ax)
        self.save_plot(fig, "pca_cluster_plot.png")
        return self.output_dir / "pca_cluster_plot.png"
