"""
Tests for model_loader.py.
Uses temporary synthetic artifacts, not production artifacts.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from clustering import FEATURES
from model_loader import (
    load_model,
    predict_customers,
    prepare_inference_features,
)


def create_artifacts(
    tmp_path,
    model_features=4,
    scaler_features=4,
    segmented=None,
    elbow=None,
):
    """Create temporary model artifacts for loader tests."""

    rng = np.random.default_rng(42)

    customers = pd.DataFrame(
        {
            "Customer ID": np.arange(1, 21),
            "Recency": rng.integers(1, 365, 20),
            "Frequency": rng.integers(1, 50, 20),
            "Monetary": rng.uniform(10, 5000, 20),
            "Return_Rate": rng.uniform(0, 0.5, 20),
        }
    )

    raw_features = customers[FEATURES].to_numpy()
    transformed = np.log1p(raw_features)

    # Fit scaler using the requested number of features.
    scaler = StandardScaler()
    scaler.fit(transformed[:, :scaler_features])

    # Fit KMeans using the requested number of features.
    model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10,
    )
    model.fit(transformed[:, :model_features])

    # PCA is independent of the scaler validation test.
    pca = PCA(n_components=2)
    pca.fit(transformed)

    if segmented is None:
        segmented = customers.copy()
        segmented["Cluster"] = model.predict(
            transformed[:, :model_features]
        )

        coordinates = pca.transform(transformed)
        segmented["PC1"] = coordinates[:, 0]
        segmented["PC2"] = coordinates[:, 1]

    metadata = {
        "model_version": "test-version",
        "features": FEATURES,
    }

    segment_mapping = {
        "0": "Champions",
        "1": "Loyal Customers",
    }

    if elbow is None:
        elbow = [
            {"k": 2, "inertia": 100.0, "silhouette": 0.4}
        ]

    joblib.dump(model, tmp_path / "kmeans.joblib")
    joblib.dump(scaler, tmp_path / "scaler.joblib")
    joblib.dump(pca, tmp_path / "pca.joblib")
    joblib.dump(segmented, tmp_path / "segmented.joblib")

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    (tmp_path / "segment_mapping.json").write_text(
        json.dumps(segment_mapping),
        encoding="utf-8",
    )

    (tmp_path / "elbow.json").write_text(
        json.dumps(elbow),
        encoding="utf-8",
    )

    return customers, scaler, model
  


# -------------------------
# Artifact loading tests
# -------------------------

def test_load_model_successfully(tmp_path):
    create_artifacts(tmp_path)

    bundle = load_model(tmp_path)

    assert bundle.metadata["model_version"] == "test-version"
    assert bundle.model.n_clusters == 2
    assert len(bundle.segmented) == 20
    assert bundle.segment_mapping[0] == "Champions"
    assert len(bundle.elbow_results) == 1


def test_load_model_missing_artifact(tmp_path):
    create_artifacts(tmp_path)

    (tmp_path / "pca.joblib").unlink()

    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        load_model(tmp_path)


def test_load_model_empty_artifact(tmp_path):
    create_artifacts(tmp_path)

    (tmp_path / "pca.joblib").write_bytes(b"")

    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        load_model(tmp_path)


def test_load_model_rejects_wrong_feature_order(tmp_path):
    create_artifacts(tmp_path)

    metadata = {
        "model_version": "test-version",
        "features": list(reversed(FEATURES)),
    }

    (tmp_path / "metadata.json").write_text(
        json.dumps(metadata), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="feature order"):
        load_model(tmp_path)


def test_load_model_rejects_non_list_elbow(tmp_path):
    create_artifacts(tmp_path)

    (tmp_path / "elbow.json").write_text(
        json.dumps({"k": 2}), encoding="utf-8"
    )

    with pytest.raises(TypeError, match="must contain a list"):
        load_model(tmp_path)


def test_load_model_rejects_invalid_elbow_entry(tmp_path):
    create_artifacts(
        tmp_path,
        elbow=[{"k": 2, "inertia": 100}],
    )

    with pytest.raises(ValueError, match="Invalid elbow"):
        load_model(tmp_path)


def test_load_model_rejects_non_dataframe_segmented(tmp_path):
    create_artifacts(tmp_path, segmented=["invalid", "data"])

    with pytest.raises(TypeError, match="must contain a DataFrame"):
        load_model(tmp_path)


def test_load_model_rejects_missing_segmented_columns(tmp_path):
    customers, _, _ = create_artifacts(tmp_path)

    segmented = customers.drop(columns=["PC1"]) if "PC1" in customers else customers.copy()
    joblib.dump(segmented, tmp_path / "segmented.joblib")

    with pytest.raises(ValueError, match="missing columns"):
        load_model(tmp_path)


def test_load_model_rejects_wrong_model_feature_count(tmp_path):
    create_artifacts(tmp_path, model_features=3)

    with pytest.raises(ValueError, match="KMeans feature count"):
        load_model(tmp_path)


def test_load_model_rejects_wrong_scaler_feature_count(tmp_path):
    create_artifacts(tmp_path, scaler_features=3)

    with pytest.raises(ValueError, match="Scaler feature count"):
        load_model(tmp_path)


# -------------------------
# Inference preprocessing
# -------------------------

def test_prepare_inference_features_successfully(tmp_path):
    customers, scaler, _ = create_artifacts(tmp_path)

    result = prepare_inference_features(
        customers[FEATURES].head(5),
        scaler,
    )

    assert result.shape == (5, len(FEATURES))
    assert list(result.columns) == FEATURES
    assert result.index.tolist() == [0, 1, 2, 3, 4]
    assert np.isfinite(result.to_numpy()).all()


def test_prepare_inference_features_rejects_missing_feature(tmp_path):
    customers, scaler, _ = create_artifacts(tmp_path)

    invalid_customers = customers[FEATURES].drop(
        columns=[FEATURES[0]]
    )

    with pytest.raises(ValueError, match="Missing input features"):
        prepare_inference_features(invalid_customers, scaler)


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_prepare_inference_features_rejects_non_finite_values(
    tmp_path, invalid_value
):
    customers, scaler, _ = create_artifacts(tmp_path)

    invalid_customers = customers[FEATURES].head(2).copy()
    invalid_customers.loc[0, FEATURES[0]] = invalid_value

    with pytest.raises(ValueError, match="NaN or infinite"):
        prepare_inference_features(invalid_customers, scaler)


def test_prepare_inference_features_rejects_negative_values(tmp_path):
    customers, scaler, _ = create_artifacts(tmp_path)

    invalid_customers = customers[FEATURES].head(2).copy()
    invalid_customers.loc[0, "Recency"] = -1

    with pytest.raises(ValueError, match="non-negative"):
        prepare_inference_features(invalid_customers, scaler)


# -------------------------
# Prediction tests
# -------------------------

def test_predict_customers_successfully(tmp_path):
    customers, _, _ = create_artifacts(tmp_path)

    bundle = load_model(tmp_path)

    predictions = predict_customers(
        customers[FEATURES].head(5),
        bundle,
    )

    assert len(predictions) == 5
    assert set(predictions).issubset({0, 1})


def test_predict_customers_rejects_invalid_input(tmp_path):
    customers, _, _ = create_artifacts(tmp_path)

    bundle = load_model(tmp_path)

    invalid_customers = customers[FEATURES].head(2).copy()
    invalid_customers.loc[0, "Monetary"] = -10

    with pytest.raises(ValueError, match="non-negative"):
        predict_customers(invalid_customers, bundle)
