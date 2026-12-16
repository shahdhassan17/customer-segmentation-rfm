"""
train.py

Offline training pipeline:
1. Load and prepare customer data.
2. Validate model features.
3. Transform and scale features.
4. Train KMeans.
5. Evaluate the model.
6. Calculate elbow and silhouette scores for different K values.
7. Fit PCA for visualization.
8. Save reproducible model artifacts.
"""
import argparse
import hashlib
import json
import logging
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import sklearn
from sklearn.metrics import silhouette_score

from clustering import (
    FEATURES,
    cluster_summary,
    find_best_k,
    label_segments,
    prepare_features,
    run_kmeans,
    run_pca,
)
from config import get_settings
from data_pipeline import build_full_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("training")

settings = get_settings()

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def calculate_file_hash(file_path: Path) -> str:
    """Return SHA256 hash of the source dataset."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def _train(k: int | None = None, mlflow_run_id: str | None = None) -> dict:
    """Run the complete offline training pipeline."""

    k = k or settings.default_k

    logger.info("Starting training with k=%d", k)

    # 1. Load and prepare customer data
    rfm_behavior = build_full_dataset(settings.data_path)

    if rfm_behavior.empty:
        raise ValueError("Training dataset is empty.")

    missing_features = [
        col for col in FEATURES
        if col not in rfm_behavior.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    if rfm_behavior[FEATURES].isna().any().any():
        raise ValueError(
            "Missing values found in model features."
        )

    if (rfm_behavior[FEATURES] < 0).any().any():
        raise ValueError(
            "Negative values found before log transformation."
        )

    if k < 2 or k >= len(rfm_behavior):
        raise ValueError(
            f"Invalid k={k} for {len(rfm_behavior)} customers."
        )

    logger.info(
        "Loaded %d customers",
        len(rfm_behavior),
    )

    # 2. Feature preparation
    scaled_df, scaler = prepare_features(rfm_behavior)

    # 3. Train KMeans
    labels, kmeans = run_kmeans(scaled_df, k)

    segmented = rfm_behavior.copy()
    segmented["Cluster"] = labels

    # 4. Cluster profiling and segment names
    summary = cluster_summary(segmented)
    segment_mapping = label_segments(summary)

    # 5. Model evaluation
    silhouette = float(
        silhouette_score(
            scaled_df,
            labels,
            sample_size=min(2000, len(scaled_df)),
            random_state=42,
        )
    )

    inertia = float(kmeans.inertia_)

    logger.info(
        "Model evaluation completed. Silhouette: %.4f",
        silhouette,
    )

    # 5.1. Elbow evaluation for different K values
    elbow_results = find_best_k(
        scaled_df,
        k_range=range(2, 11),
    )

    elbow_data = [
        {
            "k": int(k_value),
            "inertia": float(inertia_value),
            "silhouette": float(silhouette_value),
        }
        for k_value, inertia_value, silhouette_value in zip(
            elbow_results["k_range"],
            elbow_results["inertia"],
            elbow_results["silhouette"],
        )
    ]

    logger.info(
        "Elbow evaluation completed for K=2 to K=10."
    )

    # 6. PCA for dashboard visualization
    pca_coordinates, pca = run_pca(
        scaled_df,
        n_components=2,
    )

    segmented["PC1"] = pca_coordinates[:, 0]
    segmented["PC2"] = pca_coordinates[:, 1]

    # 7. Dataset fingerprint
    dataset_path = Path(settings.data_path).resolve()

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    dataset_hash = calculate_file_hash(dataset_path)

    # 8. Save model artifacts
    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        kmeans,
        ARTIFACTS_DIR / "kmeans.joblib",
    )

    joblib.dump(
        scaler,
        ARTIFACTS_DIR / "scaler.joblib",
    )

    joblib.dump(
        pca,
        ARTIFACTS_DIR / "pca.joblib",
    )

    joblib.dump(
        segmented,
        ARTIFACTS_DIR / "segmented.joblib",
    )

    # Save segment mapping
    mapping_json = {
        str(cluster_id): name
        for cluster_id, name in segment_mapping.items()
    }

    with (
        ARTIFACTS_DIR / "segment_mapping.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            mapping_json,
            file,
            indent=4,
        )

    # Save elbow evaluation
    with (
        ARTIFACTS_DIR / "elbow.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            elbow_data,
            file,
            indent=4,
        )

    # 9. Model metadata
    trained_at = datetime.now(UTC)

    metadata = {
        "model_name": "customer-segmentation-kmeans",
        "model_version": trained_at.strftime(
            "%Y%m%dT%H%M%SZ"
        ),
        "trained_at": trained_at.isoformat(),
        "mlflow_run_id": mlflow_run_id,
        "algorithm": "KMeans",
        "n_clusters": k,
        "features": FEATURES,
        "preprocessing": [
            "log1p",
            "StandardScaler",
        ],
        "dataset": {
            "path": dataset_path.name,
            "sha256": dataset_hash,
            "customers": len(rfm_behavior),
        },
        "evaluation": {
            "inertia": inertia,
            "silhouette_score": silhouette,
        },
        "elbow_evaluation": elbow_data,
        "pca": {
            "n_components": 2,
            "explained_variance_ratio": (
                pca.explained_variance_ratio_.tolist()
            ),
        },
        "cluster_sizes": {
            str(int(cluster_id)): int(count)
            for cluster_id, count in (
                segmented["Cluster"].value_counts().items()
            )
        },
        "segment_mapping": mapping_json,
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "random_state": 42,
    }

    with (
        ARTIFACTS_DIR / "metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    logger.info("Training completed successfully.")
    logger.info("Silhouette score: %.4f", silhouette)
    logger.info("Inertia: %.2f", inertia)
    logger.info(
        "Artifacts saved in %s",
        ARTIFACTS_DIR.resolve(),
    )

    return metadata

def train(k: int | None = None) -> dict:
    """Run training and track the experiment with MLflow."""

    k = k or settings.default_k

    # Connect to MLflow (override with the MLFLOW_TRACKING_URI env var)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    mlflow.set_experiment("customer-segmentation-rfm")

    with mlflow.start_run(run_name=f"kmeans-k-{k}") as run:

        # Log training parameters
        mlflow.log_params({
            "algorithm": "KMeans",
            "n_clusters": k,
            "features": ",".join(FEATURES),
            "preprocessing": "log1p,StandardScaler",
            "random_state": 42,
        })

        # Execute the existing training pipeline
        # The run id is saved in metadata.json, so the deployed model can be
        # traced back to this exact MLflow run.
        metadata = _train(k=k, mlflow_run_id=run.info.run_id)

        # Log evaluation metrics
        mlflow.log_metrics({
            "silhouette_score": metadata["evaluation"]["silhouette_score"],
            "inertia": metadata["evaluation"]["inertia"],
            "customers_count": metadata["dataset"]["customers"],
            "pca_variance_pc1": metadata["pca"]["explained_variance_ratio"][0],
            "pca_variance_pc2": metadata["pca"]["explained_variance_ratio"][1],
        })

        # Log dataset and model information
        mlflow.set_tags({
            "model_name": metadata["model_name"],
            "model_version": metadata["model_version"],
            "dataset_sha256": metadata["dataset"]["sha256"],
            "algorithm": metadata["algorithm"],
        })

        # Log all saved model artifacts
        mlflow.log_artifacts(
            str(ARTIFACTS_DIR),
            artifact_path="model_artifacts",
        )

        logger.info("MLflow tracking completed.")

    return metadata        


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the customer segmentation model."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help=(
            "Number of clusters. "
            "Defaults to config default_k."
        ),
    )

    args = parser.parse_args()

    train(k=args.k)
