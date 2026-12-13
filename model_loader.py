"""
model_loader.py

Loads trained model artifacts for inference.
This module does not perform model training.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clustering import FEATURES

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


@dataclass
class ModelBundle:
    model: object
    scaler: object
    pca: object
    metadata: dict
    segment_mapping: dict
    segmented: pd.DataFrame
    elbow_results: list[dict]


def load_model(artifacts_dir: Path = ARTIFACTS_DIR) -> ModelBundle:
    """Load and validate all artifacts required by the API."""

    artifacts_dir = Path(artifacts_dir)

    required_files = [
        "kmeans.joblib",
        "scaler.joblib",
        "pca.joblib",
        "metadata.json",
        "segment_mapping.json",
        "segmented.joblib",
        "elbow.json",
    ]

    missing = [
        filename
        for filename in required_files
        if not (artifacts_dir / filename).is_file()
        or (artifacts_dir / filename).stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing or empty model artifacts: {missing}"
        )

    with (artifacts_dir / "metadata.json").open(
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    with (artifacts_dir / "segment_mapping.json").open(
        encoding="utf-8"
    ) as file:
        segment_mapping = json.load(file)

    with (artifacts_dir / "elbow.json").open(
        encoding="utf-8"
    ) as file:
        elbow_results = json.load(file)

    if metadata.get("features") != FEATURES:
        raise ValueError(
            "Model feature order does not match current FEATURES."
        )

    if not isinstance(elbow_results, list):
        raise TypeError("elbow.json must contain a list.")

    for item in elbow_results:
        if not all(
            key in item
            for key in ("k", "inertia", "silhouette")
        ):
            raise ValueError(
                "Invalid elbow.json entry."
            )

    model = joblib.load(artifacts_dir / "kmeans.joblib")
    scaler = joblib.load(artifacts_dir / "scaler.joblib")
    pca = joblib.load(artifacts_dir / "pca.joblib")
    segmented = joblib.load(artifacts_dir / "segmented.joblib")

    if not isinstance(segmented, pd.DataFrame):
        raise TypeError(
            "segmented.joblib must contain a DataFrame."
        )

    required_columns = set(FEATURES) | {
        "Customer ID",
        "Cluster",
        "PC1",
        "PC2",
    }

    missing_columns = required_columns - set(segmented.columns)

    if missing_columns:
        raise ValueError(
            f"Segmented data is missing columns: {missing_columns}"
        )

    if model.n_features_in_ != len(FEATURES):
        raise ValueError(
            "KMeans feature count is inconsistent."
        )

    if scaler.n_features_in_ != len(FEATURES):
        raise ValueError(
            "Scaler feature count is inconsistent."
        )

    logger.info(
        "Loaded model version %s with %d clusters",
        metadata.get("model_version"),
        model.n_clusters,
    )

    return ModelBundle(
        model=model,
        scaler=scaler,
        pca=pca,
        metadata=metadata,
        segment_mapping={
            int(cluster_id): name
            for cluster_id, name in segment_mapping.items()
        },
        segmented=segmented,
        elbow_results=elbow_results,
    )


def prepare_inference_features(
    customers: pd.DataFrame,
    scaler,
) -> pd.DataFrame:
    """Apply the exact training transformations to new customers."""

    missing = [
        feature for feature in FEATURES
        if feature not in customers.columns
    ]

    if missing:
        raise ValueError(
            f"Missing input features: {missing}"
        )

    features = customers[FEATURES].copy()

    if not np.isfinite(
        features.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Features contain NaN or infinite values."
        )

    if (features < 0).any().any():
        raise ValueError(
            "Features must be non-negative."
        )

    transformed = np.log1p(features)
    scaled = scaler.transform(transformed)

    return pd.DataFrame(
        scaled,
        columns=FEATURES,
        index=customers.index,
    )


def predict_customers(
    customers: pd.DataFrame,
    bundle: ModelBundle,
) -> np.ndarray:
    """Predict cluster assignments without retraining."""

    scaled = prepare_inference_features(
        customers,
        bundle.scaler,
    )

    return bundle.model.predict(scaled)
