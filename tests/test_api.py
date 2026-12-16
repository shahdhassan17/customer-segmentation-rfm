"""
tests/test_api.py

API tests using a small synthetic model bundle.
No real Excel dataset or offline training pipeline is required.

Run with:
    python -m pytest -v
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import main as main_module
from clustering import (
    cluster_summary,
    label_segments,
    prepare_features,
    run_kmeans,
    run_pca,
)
from model_loader import ModelBundle


def _fake_rfm_dataset(n_customers: int = 40) -> pd.DataFrame:
    """Create a deterministic synthetic customer dataset."""

    rng = np.random.default_rng(seed=42)

    return pd.DataFrame(
        {
            "Customer ID": np.arange(1, n_customers + 1),
            "Recency": rng.integers(1, 365, n_customers),
            "Frequency": rng.integers(1, 50, n_customers),
            "Monetary": rng.uniform(10, 5000, n_customers).round(2),
            "Return_Rate": rng.uniform(0, 0.5, n_customers).round(3),
        }
    )


def _fake_model_bundle() -> ModelBundle:
    """Build a small trained model bundle for API testing."""

    customers = _fake_rfm_dataset()

    scaled_df, scaler = prepare_features(customers)

    labels, model = run_kmeans(scaled_df, k=4)

    segmented = customers.copy()
    segmented["Cluster"] = labels

    coordinates, pca = run_pca(
        scaled_df,
        n_components=2,
    )

    segmented["PC1"] = coordinates[:, 0]
    segmented["PC2"] = coordinates[:, 1]

    summary = cluster_summary(segmented)
    segment_mapping = label_segments(summary)

    elbow_results = [
        {
            "k": k,
            "inertia": float(10000 / k),
            "silhouette": 0.4 - (k * 0.01),
        }
        for k in range(2, 11)
    ]

    return ModelBundle(
        model=model,
        scaler=scaler,
        pca=pca,
        metadata={
            "model_version": "test-version",
            "features": [
                "Recency",
                "Frequency",
                "Monetary",
                "Return_Rate",
            ],
        },
        segment_mapping=segment_mapping,
        segmented=segmented,
        elbow_results=elbow_results,
    )


@pytest.fixture
def client(monkeypatch):
    """
    Replace artifact loading with a synthetic model bundle.

    The API still runs its real startup and endpoint logic.
    """

    bundle = _fake_model_bundle()

    load_calls = []

    def fake_load_model():
        load_calls.append(True)
        return bundle

    monkeypatch.setattr(
        main_module,
        "load_model",
        fake_load_model,
    )

    with TestClient(main_module.app) as test_client:
        yield test_client, load_calls


def test_health_ok_after_startup(client):
    test_client, _ = client

    response = test_client.get("/api/health")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "ok"
    assert body["customers_loaded"] == 40
    assert body["active_k"] == 4


def test_clusters_summary_has_segment_names(client):
    test_client, _ = client

    response = test_client.get("/api/clusters/summary")

    assert response.status_code == 200

    rows = response.json()

    assert len(rows) == 4

    for row in rows:
        assert row["segment_name"]
        assert row["Customers"] > 0


def test_clusters_sizes_percentages_sum_to_100(client):
    test_client, _ = client

    response = test_client.get("/api/clusters/sizes")

    assert response.status_code == 200

    sizes = response.json()

    assert round(sum(item["percentage"] for item in sizes)) == 100
    assert sum(item["count"] for item in sizes) == 40


def test_clusters_pca_returns_one_point_per_customer(client):
    test_client, _ = client

    response = test_client.get("/api/clusters/pca")

    assert response.status_code == 200
    assert len(response.json()) == 40

    first_point = response.json()[0]

    assert "pc1" in first_point
    assert "pc2" in first_point
    assert "cluster" in first_point


def test_customer_detail_found(client):
    test_client, _ = client

    response = test_client.get("/api/customers/1")

    assert response.status_code == 200

    body = response.json()

    assert body["Customer ID"] == 1
    assert "Cluster" in body
    assert body["segment_name"]


def test_customer_detail_not_found(client):
    test_client, _ = client

    response = test_client.get("/api/customers/9999")

    assert response.status_code == 404


def test_list_customers_pagination(client):
    test_client, _ = client

    response = test_client.get(
        "/api/customers",
        params={
            "limit": 10,
            "offset": 0,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["total"] == 40
    assert len(body["results"]) == 10


def test_list_customers_rejects_oversized_limit(client):
    test_client, _ = client

    response = test_client.get(
        "/api/customers",
        params={"limit": 1000},
    )

    assert response.status_code == 422


def test_elbow_endpoint_returns_saved_results(client):
    test_client, _ = client

    response = test_client.get(
        "/api/clusters/elbow",
        params={
            "k_min": 2,
            "k_max": 5,
        },
    )

    assert response.status_code == 200

    points = response.json()

    assert len(points) == 4
    assert [point["k"] for point in points] == [2, 3, 4, 5]

    assert all("silhouette" in point for point in points)
    assert all("inertia" in point for point in points)


def test_elbow_rejects_invalid_range(client):
    test_client, _ = client

    response = test_client.get(
        "/api/clusters/elbow",
        params={
            "k_min": 5,
            "k_max": 3,
        },
    )

    assert response.status_code == 400


def test_refresh_reloads_model_without_training(client):
    test_client, load_calls = client

    # One call happens during application startup.
    assert len(load_calls) == 1

    response = test_client.post("/api/refresh")

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "reloaded"
    assert body["k"] == 4

    # A second artifact-loading call happens during refresh.
    assert len(load_calls) == 2


def test_refresh_keeps_api_ready(client):
    test_client, _ = client

    test_client.post("/api/refresh")

    response = test_client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_loading_failure_during_startup(monkeypatch):
    from fastapi.testclient import TestClient

    failed_cache = main_module.PipelineCache()
    monkeypatch.setattr(main_module, "cache", failed_cache)

    def raise_loading_error():
        raise RuntimeError("Model artifacts are missing")

    monkeypatch.setattr(main_module, "load_model", raise_loading_error)

    with TestClient(main_module.app) as test_client:
        response = test_client.get("/api/health")

    # 503 so a Kubernetes readiness probe takes the pod out of service.
    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["detail"] == "Model artifacts are missing"


def test_ensure_ready_returns_503_when_model_is_missing(client):
    api_client, _ = client

    main_module.cache.bundle = None
    main_module.cache.error = "Model unavailable"

    response = api_client.get("/api/clusters/summary")

    assert response.status_code == 503
    assert response.json()["detail"] == "Model unavailable"


def test_dashboard_returns_500_when_file_is_missing(
    client, monkeypatch, tmp_path
):
    api_client, _ = client

    settings_stub = type(
        "SettingsStub",
        (),
        {"templates_dir": tmp_path},
    )()

    monkeypatch.setattr(main_module, "settings", settings_stub)

    response = api_client.get("/")

    assert response.status_code == 500
    assert "dashboard.html not found" in response.text


def test_dashboard_returns_html_when_file_exists(
    client, monkeypatch, tmp_path
):
    api_client, _ = client

    dashboard_file = tmp_path / "dashboard.html"
    dashboard_file.write_text(
        "<html><body>Test Dashboard</body></html>",
        encoding="utf-8",
    )

    settings_stub = type(
        "SettingsStub",
        (),
        {"templates_dir": tmp_path},
    )()

    monkeypatch.setattr(main_module, "settings", settings_stub)

    response = api_client.get("/")

    assert response.status_code == 200
    assert "Test Dashboard" in response.text


def test_api_info_returns_documentation_links(client):
    api_client, _ = client

    response = api_client.get("/api")

    assert response.status_code == 200
    assert "/docs" in response.text
    assert "Dashboard" in response.text


def test_health_returns_error_when_model_is_not_loaded(client):
    api_client, _ = client

    main_module.cache.bundle = None
    main_module.cache.error = None

    response = api_client.get("/api/health")

    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["detail"] == "Model not loaded."


def test_refresh_returns_500_when_model_loading_fails(
    client, monkeypatch
):
    api_client, _ = client

    def raise_loading_error():
        raise RuntimeError("Cannot load new model")

    monkeypatch.setattr(main_module, "load_model", raise_loading_error)

    response = api_client.post("/api/refresh")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to reload model: Cannot load new model"
    )
    assert main_module.cache.error == "Cannot load new model"


def test_elbow_returns_404_when_no_results_match(client):
    api_client, _ = client

    response = api_client.get(
        "/api/clusters/elbow",
        params={"k_min": 11, "k_max": 12},
    )

    assert response.status_code == 404
    assert "No elbow results available" in response.json()["detail"]


def test_list_customers_filters_by_cluster(client):
    api_client, _ = client

    response = api_client.get(
        "/api/customers",
        params={"cluster": 0, "limit": 200},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == len(
        main_module.cache.segmented[
            main_module.cache.segmented["Cluster"] == 0
        ]
    )
    assert all(
        customer["Cluster"] == 0
        for customer in data["results"]
    )


# -------------------------
# Model traceability, inference and metrics
# -------------------------

def test_health_reports_model_version(client):
    api_client, _ = client

    body = api_client.get("/api/health").json()

    assert body["model_version"] == "test-version"
    assert body["mlflow_run_id"] is None


def test_predict_returns_a_known_segment(client):
    api_client, _ = client

    response = api_client.post(
        "/api/predict",
        json={"recency": 5, "frequency": 40, "monetary": 4500, "return_rate": 0.0},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["cluster"] in main_module.cache.segment_names
    assert body["segment_name"] == main_module.cache.segment_names[body["cluster"]]
    assert body["model_version"] == "test-version"


def test_predict_matches_training_assignment(client):
    api_client, _ = client

    customer = main_module.cache.segmented.iloc[0]

    response = api_client.post(
        "/api/predict",
        json={
            "recency": int(customer["Recency"]),
            "frequency": int(customer["Frequency"]),
            "monetary": float(customer["Monetary"]),
            "return_rate": float(customer["Return_Rate"]),
        },
    )

    assert response.json()["cluster"] == int(customer["Cluster"])


@pytest.mark.parametrize(
    "payload",
    [
        {"recency": -1, "frequency": 1, "monetary": 10},
        {"recency": 1, "frequency": 0, "monetary": 10},
        {"recency": 1, "frequency": 1, "monetary": 10, "return_rate": 1.5},
        {"recency": 1, "frequency": 1},
    ],
)
def test_predict_rejects_invalid_input(client, payload):
    api_client, _ = client

    assert api_client.post("/api/predict", json=payload).status_code == 422


def test_predict_returns_503_without_model(client):
    api_client, _ = client

    main_module.cache.bundle = None

    response = api_client.post(
        "/api/predict",
        json={"recency": 5, "frequency": 4, "monetary": 450},
    )

    assert response.status_code == 503


def test_metrics_expose_model_state(client):
    api_client, _ = client

    api_client.post(
        "/api/predict",
        json={"recency": 5, "frequency": 4, "monetary": 450},
    )

    metrics = api_client.get("/metrics").text

    assert "segmentation_model_loaded 1.0" in metrics
    assert 'segmentation_model_info{k="4"' in metrics
    assert "segmentation_segment_customers{" in metrics
    assert "segmentation_predictions_total{" in metrics
