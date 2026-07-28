"""Flask application for customer segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Any

from flask import Flask, render_template, request, send_from_directory

from src.clustering import CustomerClusterer
from src.preprocessing import DataPreprocessor
from src.utils import build_feature_frame, configure_logging, validate_payload
from src.visualization import Visualizer

app = Flask(__name__)
app.config["SECRET_KEY"] = "customer-segmentation-demo"
configure_logging("app.log")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers.csv"
MODEL_PATH = BASE_DIR / "model" / "kmeans_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_FILES = [
    "correlation_heatmap.png",
    "cluster_scatter.png",
    "pca_cluster_plot.png",
    "elbow_curve.png",
    "silhouette_score.png",
]

preprocessor = DataPreprocessor(DATA_PATH)
clusterer = CustomerClusterer(MODEL_PATH)
visualizer = Visualizer(OUTPUT_DIR)


def initialize_app() -> None:
    """Load or train the model once when the app starts."""
    try:
        _, scaled_features = preprocessor.preprocess()
        clusterer.find_optimal_clusters(scaled_features)
        clusterer.train_model(scaled_features, n_clusters=4, scaler=preprocessor.scaler)
        visualizer.create_eda_plots(preprocessor.cleaned_data, clusterer.cluster_labels)
        visualizer.create_elbow_and_silhouette(clusterer.inertia_values, clusterer.silhouette_scores)
        visualizer.create_pca_plot(
            preprocessor.cleaned_data.assign(Gender=preprocessor.cleaned_data["Gender"].astype(float)),
            clusterer.cluster_labels or [],
        )
    except Exception as exc:
        logging.exception("Initialization failed: %s", exc)


initialize_app()


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    """Render the homepage and handle prediction requests."""
    if request.method == "POST":
        payload = request.form.to_dict()
        valid, error = validate_payload(payload)
        if not valid:
            return render_template("index.html", cluster_id=None, insight=None, error=error, output_files=OUTPUT_FILES)

        try:
            features = build_feature_frame(payload)
            transformed_features = preprocessor.transform_features(features)
            cluster_id = int(clusterer.predict_segment(transformed_features)[0])
            cluster_labels = clusterer.cluster_labels if clusterer.cluster_labels is not None else []
            insights = clusterer.get_cluster_insights(preprocessor.cleaned_data, cluster_labels)
            insight = insights.get(cluster_id, {
                "description": "Customer segment identified.",
                "recommendation": "Personalize the customer experience.",
                "strategy": "Apply targeted marketing for better engagement.",
            })
            return render_template(
                "index.html",
                cluster_id=cluster_id,
                insight=insight,
                error=None,
                output_files=OUTPUT_FILES,
            )
        except Exception as exc:
            logging.exception("Prediction failed: %s", exc)
            return render_template("index.html", cluster_id=None, insight=None, error="Prediction failed. Please try again.", output_files=OUTPUT_FILES)

    return render_template(
        "index.html",
        cluster_id=None,
        insight=None,
        error=None,
        output_files=OUTPUT_FILES,
    )


@app.route("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.route("/outputs/<path:filename>")
def serve_output(filename: str) -> Any:
    """Serve generated visualization files from the outputs directory."""
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
