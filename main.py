"""
main.py

FastAPI serving layer for customer segmentation.

The API loads pre-trained model artifacts.
It does not perform model training.
"""

import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import Counter, Gauge, Info
from prometheus_fastapi_instrumentator import Instrumentator

from clustering import cluster_summary
from config import get_settings
from model_loader import ModelBundle, load_model, predict_customers
from schemas import (
    ClusterSize,
    ClusterSummary,
    Customer,
    CustomerPage,
    ElbowPoint,
    HealthStatus,
    PCAPoint,
    PredictRequest,
    PredictResponse,
    RefreshResponse,
)

settings = get_settings()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("customer_segmentation")


# ---------------------------------------------------------
# Model metrics (scraped by Prometheus next to the HTTP metrics)
# ---------------------------------------------------------

MODEL_LOADED = Gauge(
    "segmentation_model_loaded",
    "1 if a trained model is loaded and serving, else 0",
)
MODEL_INFO = Info(
    "segmentation_model",
    "Version, K and MLflow run of the loaded model",
)
SEGMENT_CUSTOMERS = Gauge(
    "segmentation_segment_customers",
    "Customers per segment in the loaded model",
    ["segment"],
)
PREDICTIONS = Counter(
    "segmentation_predictions",
    "Customers scored by /api/predict, per predicted segment",
    ["segment"],
)


# ---------------------------------------------------------
# Model cache
# ---------------------------------------------------------

class PipelineCache:

    def __init__(self) -> None:
        self.bundle: ModelBundle | None = None
        self.segmented = None
        self.summary = None
        self.segment_names: dict[int, str] = {}
        self.k: int | None = None
        self.error: str | None = None

    def load(self) -> None:
        """
        Load the latest trained model artifacts.
        No training happens here.
        """

        logger.info("Loading trained model artifacts...")

        bundle = load_model()

        summary = cluster_summary(bundle.segmented)

        # Update cache only after successful loading.
        self.bundle = bundle
        self.segmented = bundle.segmented
        self.summary = summary
        self.segment_names = bundle.segment_mapping
        self.k = bundle.model.n_clusters
        self.error = None

        MODEL_LOADED.set(1)
        MODEL_INFO.info({
            "version": str(bundle.metadata.get("model_version")),
            "mlflow_run_id": str(bundle.metadata.get("mlflow_run_id") or ""),
            "k": str(self.k),
        })
        SEGMENT_CUSTOMERS.clear()
        for cluster_id, count in self.segmented["Cluster"].value_counts().items():
            segment = self.segment_names.get(int(cluster_id), f"Segment {cluster_id}")
            SEGMENT_CUSTOMERS.labels(segment).set(int(count))

        logger.info(
            "Model ready: %d customers, %d clusters, version %s",
            len(self.segmented),
            self.k,
            bundle.metadata.get("model_version"),
        )

    def ensure_ready(self) -> None:
        if self.bundle is None:
            raise HTTPException(
                status_code=503,
                detail=self.error or "Model is not loaded.",
            )


cache = PipelineCache()


# ---------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        cache.load()

    except Exception as exc:
        cache.error = str(exc)

        logger.exception("Model loading failed")

    yield

    # No external resources to release
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics",
    include_in_schema=False,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------
# Static files
# ---------------------------------------------------------

static_dir = settings.base_dir / "static"

if static_dir.exists():
    app.mount(
        "/static",
        StaticFiles(directory=str(static_dir)),
        name="static",
    )


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------

@app.get(
    "/",
    response_class=HTMLResponse,
    include_in_schema=False,
)
def root():

    dashboard_file = settings.templates_dir / "dashboard.html"

    if not dashboard_file.exists():
        return HTMLResponse(
            "<h1>dashboard.html not found</h1>"
            "<p>Make sure templates/dashboard.html exists next to main.py.</p>",
            status_code=500,
        )

    return HTMLResponse(
        dashboard_file.read_text(encoding="utf-8")
    )


@app.get(
    "/api",
    response_class=HTMLResponse,
    include_in_schema=False,
)
def api_info():

    return (
        "<p>Customer Segmentation API. "
        "Docs at <a href='/docs'>/docs</a>. "
        "Dashboard at <a href='/'>/</a>.</p>"
    )


# ---------------------------------------------------------
# Health
# ---------------------------------------------------------

@app.get(
    "/api/health",
    response_model=HealthStatus,
    tags=["meta"],
)
def health(response: Response):
    """
    200 when a model is loaded, 503 when it is not, so a Kubernetes
    readiness probe stops sending traffic to a pod that cannot serve.
    """

    if cache.bundle is None:
        response.status_code = 503
        return HealthStatus(
            status="error",
            detail=cache.error or "Model not loaded.",
        )

    return HealthStatus(
        status="ok",
        customers_loaded=len(cache.segmented),
        active_k=cache.k,
        model_version=cache.bundle.metadata.get("model_version"),
        mlflow_run_id=cache.bundle.metadata.get("mlflow_run_id"),
    )


# ---------------------------------------------------------
# Reload model
# ---------------------------------------------------------

@app.post(
    "/api/refresh",
    response_model=RefreshResponse,
    tags=["meta"],
)
def refresh_data():

    """
    Reload the latest trained artifacts.

    To train a new model, run train.py separately.
    """

    try:
        cache.load()

    except Exception as exc:
        cache.error = str(exc)

        logger.exception("Failed to reload model")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to reload model: {exc}",
        ) from exc

    return RefreshResponse(
        status="reloaded",
        k=cache.k,
    )


# ---------------------------------------------------------
# Cluster summary
# ---------------------------------------------------------

@app.get(
    "/api/clusters/summary",
    response_model=list[ClusterSummary],
    tags=["clusters"],
)
def clusters_summary():

    cache.ensure_ready()

    rows = cache.summary.reset_index().to_dict(
        orient="records"
    )

    for row in rows:
        row["segment_name"] = cache.segment_names.get(
            int(row["Cluster"]),
            f"Segment {row['Cluster']}",
        )

    return rows


# ---------------------------------------------------------
# Cluster sizes
# ---------------------------------------------------------

@app.get(
    "/api/clusters/sizes",
    response_model=list[ClusterSize],
    tags=["clusters"],
)
def clusters_sizes():

    cache.ensure_ready()

    counts = (
        cache.segmented["Cluster"]
        .value_counts()
        .sort_index()
    )

    percentages = (
        counts / counts.sum() * 100
    ).round(2)

    return [
        ClusterSize(
            cluster=int(cluster_id),
            segment_name=cache.segment_names.get(
                int(cluster_id),
                f"Segment {cluster_id}",
            ),
            count=int(counts[cluster_id]),
            percentage=float(percentages[cluster_id]),
        )
        for cluster_id in counts.index
    ]


# ---------------------------------------------------------
# PCA visualization
# ---------------------------------------------------------

@app.get(
    "/api/clusters/pca",
    response_model=list[PCAPoint],
    tags=["clusters"],
)
def clusters_pca():

    cache.ensure_ready()

    segmented = cache.segmented

    return [
        PCAPoint(
            customer_id=int(customer_id),
            pc1=float(pc1),
            pc2=float(pc2),
            cluster=int(cluster),
        )
        for customer_id, pc1, pc2, cluster in zip(
            segmented["Customer ID"],
            segmented["PC1"],
            segmented["PC2"],
            segmented["Cluster"],
        )
    ]


# ---------------------------------------------------------
# Elbow visualization
# ---------------------------------------------------------

@app.get(
    "/api/clusters/elbow",
    response_model=list[ElbowPoint],
    tags=["clusters"],
)
def clusters_elbow(
    k_min: int = Query(default=2, ge=2, le=19),
    k_max: int = Query(default=10, ge=3, le=20),
):

    cache.ensure_ready()

    if k_min >= k_max:
        raise HTTPException(
            status_code=400,
            detail="k_min must be less than k_max",
        )

    results = [
        ElbowPoint(
            k=item["k"],
            inertia=item["inertia"],
            silhouette=item["silhouette"],
        )
        for item in cache.bundle.elbow_results
        if k_min <= item["k"] <= k_max
    ]

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No elbow results available for this K range.",
        )

    return results


# ---------------------------------------------------------
# Customer details
# ---------------------------------------------------------

@app.get(
    "/api/customers/{customer_id}",
    response_model=Customer,
    tags=["customers"],
)
def customer_detail(customer_id: int):

    cache.ensure_ready()

    row = cache.segmented[
        cache.segmented["Customer ID"] == customer_id
    ]

    if row.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Customer {customer_id} not found",
        )

    record = row.iloc[0].to_dict()

    record["segment_name"] = cache.segment_names.get(
        int(record["Cluster"])
    )

    return record


# ---------------------------------------------------------
# Customer listing and pagination
# ---------------------------------------------------------

@app.get(
    "/api/customers",
    response_model=CustomerPage,
    tags=["customers"],
)
def list_customers(
    cluster: int | None = Query(
        default=None,
        description="Filter to a single cluster id",
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=200,
        description="Rows per page (max 200)",
    ),
    offset: int = Query(
        default=0,
        ge=0,
        description="Rows to skip",
    ),
):

    cache.ensure_ready()

    segmented = cache.segmented

    if cluster is not None:
        segmented = segmented[
            segmented["Cluster"] == cluster
        ]

    total = len(segmented)

    page = segmented.iloc[
        offset:offset + limit
    ].copy()

    page["segment_name"] = page["Cluster"].map(
        lambda cluster_id: cache.segment_names.get(
            int(cluster_id)
        )
    )

    return CustomerPage(
        total=total,
        limit=limit,
        offset=offset,
        results=page.to_dict(orient="records"),
    )


# ---------------------------------------------------------
# Online inference
# ---------------------------------------------------------

@app.post(
    "/api/predict",
    response_model=PredictResponse,
    tags=["model"],
)
def predict(customer: PredictRequest):
    """Assign a new customer to a segment with the loaded model (no retraining)."""

    cache.ensure_ready()

    features = pd.DataFrame([{
        "Recency": customer.recency,
        "Frequency": customer.frequency,
        "Monetary": customer.monetary,
        "Return_Rate": customer.return_rate,
    }])

    cluster = int(predict_customers(features, cache.bundle)[0])
    segment_name = cache.segment_names.get(cluster, f"Segment {cluster}")

    PREDICTIONS.labels(segment_name).inc()

    return PredictResponse(
        cluster=cluster,
        segment_name=segment_name,
        model_version=cache.bundle.metadata.get("model_version"),
    )
