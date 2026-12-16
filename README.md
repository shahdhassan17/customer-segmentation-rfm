# Customer Segmentation RFM: End-to-End MLOps

Segments the customers of an online retailer by **how recently, how often and how much they buy, and how much they return**, then takes the model all the way to production: data versioning, experiment tracking, tests, CI/CD, containers, Kubernetes and monitoring.

![How the project fits together: train, ship, serve and monitor](docs/architecture.svg)

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [How each part works](#how-each-part-works)
  1. [Data and versioning (DVC)](#1-data-and-versioning-dvc)
  2. [Features](#2-features)
  3. [Model](#3-model)
  4. [Training and experiment tracking (MLflow)](#4-training-and-experiment-tracking-mlflow)
  5. [Model bundle](#5-model-bundle)
  6. [API](#6-api)
  7. [Dashboard](#7-dashboard)
  8. [Containers](#8-containers)
  9. [CI/CD (Jenkins)](#9-cicd-jenkins)
  10. [Kubernetes (Minikube)](#10-kubernetes-minikube)
  11. [Monitoring and alerts](#11-monitoring-and-alerts)
  12. [Tests and code quality](#12-tests-and-code-quality)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Author](#author)

---

## What it does

Every customer gets four numbers:

| Feature | Meaning | Good when |
|---|---|---|
| **Recency** | Days since the last purchase | Low |
| **Frequency** | Number of distinct invoices | High |
| **Monetary** | Total spend | High |
| **Return rate** | Returned quantity ÷ purchased quantity (capped at 100%) | Low |

K-Means groups customers with similar numbers, and each group gets a business name. The model currently served (K = 4, trained on 5,878 customers):

| Segment | Customers | Days since last purchase | Invoices | Spend | Return rate |
|---|---:|---:|---:|---:|---:|
| **Champions** | 1,126 | 32 | 20.1 | £11,295 | 2% |
| **Potential Loyalists** | 2,247 | 101 | 4.6 | £1,573 | 1% |
| **At Risk (High Returns)** | 94 | 310 | 3.0 | £5,143 | 70% |
| **Lost** | 2,411 | 370 | 1.6 | £418 | 1% |

*(Segment averages, from `artifacts/segmented.joblib`.)*

Marketing can act on each group differently: reward the Champions, nurture the Potential Loyalists, win back the At Risk customers before they are gone, and stop spending on the Lost ones.

![The dashboard served by the API](docs/dashboard.png)

---

## Quick start

Python 3.14 (same as the Docker images and the committed model).

```bash
git clone https://github.com/shahdhassan17/customer-segmentation-rfm.git
cd customer-segmentation-rfm

python3 -m venv venv && source venv/bin/activate
pip install -r requirements-mlops.txt
```

**Just run the app.** A trained model is already committed in `artifacts/`, so the API works straight away:

```bash
uvicorn main:app --reload
```

| Open | For |
|---|---|
| <http://localhost:8000> | Dashboard |
| <http://localhost:8000/docs> | Interactive API docs |
| <http://localhost:8000/api/health> | Health and model version |

**Run the whole stack** (API, MLflow, Prometheus and Grafana):

```bash
docker compose up -d --build
```

**Retrain the model** (needs the dataset, see [Data](#1-data-and-versioning-dvc)):

```bash
docker compose up -d mlflow   # tracking server on :5000 (on macOS, AirPlay Receiver may already use 5000)
dvc repro                     # retrains only if data or code changed
```

---

## How each part works

### 1. Data and versioning (DVC)

**Dataset:** [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI). It holds 1,067,371 transactions from a UK online gift retailer, December 2009 to December 2011.

The Excel file is too big for Git, so Git only stores `online_retail_II.xlsx.dvc`, a small pointer holding the file's md5. Two ways to get the data:

```bash
# Option A: from the project's DVC remote (if you have access to it)
dvc pull

# Option B: straight from UCI, then check it is the exact same file
curl -L -o online_retail_ii.zip "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
unzip online_retail_ii.zip
md5sum online_retail_II.xlsx      # macOS: md5 online_retail_II.xlsx
# must print ed54ccfc5d358481c399cc11d0a244be (the md5 in online_retail_II.xlsx.dvc)
```

`dvc.yaml` defines one stage, `train`. DVC records the hash of the data and of every training file in `dvc.lock`, so `dvc repro` reruns training only when one of them changed:

```mermaid
flowchart LR
    D["online_retail_II.xlsx"] --> T["python train.py"]
    C["data_pipeline.py · clustering.py<br/>config.py · train.py"] --> T
    T --> A["artifacts/"]
```

### 2. Features

`data_pipeline.py` turns raw transactions into one row per customer:

1. **Load** both sheets of the Excel file and check the required columns are there.
2. **Clean:** drop rows without a Customer ID (243,007 rows), since they cannot be tied to anyone.
3. **Purchases:** keep rows with quantity > 0 and price > 0, and compute `Quantity × Price`.
4. **RFM:** per customer, days since the last purchase (counted from the day after the last date in the data), number of distinct invoices, and total spend.
5. **Return rate:** returned quantity (credit notes, invoices starting with `C`) divided by purchased quantity. It is capped at 100%: a few customers returned items bought before the data starts, which gave 19 customers rates of up to 300%. Capping keeps that handful from stretching the return-rate scale for everyone else.

### 3. Model

`clustering.py`:

| Step | Why |
|---|---|
| `log1p` on every feature | Spend and frequency are very skewed (one customer spent £608k). The log stops the biggest customers from dominating. |
| `StandardScaler` | Puts all four features on the same scale, so K-Means weighs them equally. |
| **K-Means**, K = 4, `random_state=42`, `n_init=10` | Groups customers. Fixed seed, so retraining on the same data gives the same model. |
| **Elbow** (inertia) + **silhouette** for K = 2 to 10 | Shows how the choice of K trades off. Current silhouette at K = 4: **0.33**. |
| **PCA**, 2 components | Only for the scatter plot on the dashboard. |

**Naming the segments.** Clusters are ranked by value: lower recency, higher frequency and higher spend rank better. The names are then spread over the full scale *Champions → Loyal Customers → Potential Loyalists → At Risk → Hibernating → Lost*, so with K = 4 the best cluster is always *Champions* and the least active is always *Lost*. A cluster whose average return rate is more than one standard deviation above the other clusters' average also gets a **(High Returns)** tag. There are no hard-coded thresholds, so the same code works on any dataset.

### 4. Training and experiment tracking (MLflow)

`train.py` runs the pipeline end to end and checks the inputs first (no missing features, no NaN, no negative values, valid K). Each run is logged to MLflow under the experiment `customer-segmentation-rfm`:

| Logged | What |
|---|---|
| Parameters | algorithm, K, features, preprocessing, random state |
| Metrics | silhouette, inertia, number of customers, PCA explained variance |
| Tags | model name and version, dataset SHA-256, algorithm |
| Artifacts | the whole `artifacts/` folder |

The MLflow **run id** is written into `artifacts/metadata.json`. The API reports it in `/api/health` and in its Prometheus metrics, so you can always trace the running model back to the exact MLflow run that produced it.

```bash
python train.py            # K from config (default 4)
python train.py --k 5      # try another K
MLFLOW_TRACKING_URI=http://my-mlflow:5000 python train.py
```

### 5. Model bundle

`artifacts/` is everything the API needs. It is committed to Git and copied into the Docker image, so the image never trains anything at runtime.

| File | Contents |
|---|---|
| `kmeans.joblib` | The trained K-Means model |
| `scaler.joblib` | The fitted `StandardScaler` (applied after `log1p`) |
| `pca.joblib` | The fitted 2D PCA |
| `segmented.joblib` | Every customer with their features, cluster and PCA coordinates |
| `segment_mapping.json` | Cluster id → segment name |
| `elbow.json` | Inertia and silhouette for K = 2 to 10 |
| `metadata.json` | Model version, MLflow run id, data SHA-256, metrics, cluster sizes, library versions |

`model_loader.py` validates the bundle before the API uses it: every file present and non-empty, feature order unchanged, and the model and scaler expecting four features.

### 6. API

`main.py` (FastAPI) loads the bundle once at startup and keeps it in memory. **No training happens in the API.**

| Endpoint | What it does |
|---|---|
| `GET /api/health` | `200` with the model version and MLflow run id, or **`503` when no model is loaded**, so Kubernetes stops routing traffic to the pod |
| `GET /api/clusters/summary` | Average R, F, M and return rate per segment |
| `GET /api/clusters/sizes` | Customers and share per segment |
| `GET /api/clusters/pca` | 2D coordinates of every customer |
| `GET /api/clusters/elbow` | Inertia and silhouette per K |
| `GET /api/customers` | Paginated customer list, filterable by cluster |
| `GET /api/customers/{id}` | One customer and their segment |
| `POST /api/predict` | **Scores a new customer** with the loaded model |
| `POST /api/refresh` | Reloads `artifacts/` from disk after a retrain, without restarting |
| `GET /metrics` | Prometheus metrics |

Scoring a new customer:

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"recency": 12, "frequency": 25, "monetary": 8000, "return_rate": 0.01}'
# {"cluster": 0, "segment_name": "Champions", "model_version": "20261216T075913Z"}
```

Inputs are validated (no negative values, return rate between 0 and 1), and the request goes through the exact same `log1p` and scaler as in training.

### 7. Dashboard

`templates/dashboard.html` is plain HTML and JavaScript with Chart.js. There is no build step, and Chart.js is served locally from `static/` so the page also works offline. It calls the API on the same host and port that served it, so it works the same on `:8000` locally, on `:8002` from Jenkins and on `:30080` in Minikube.

- KPI cards: customers, segments, average spend, average return rate, active K
- Segment sizes (doughnut) and profiles (bars)
- PCA scatter plot coloured by segment
- Elbow and silhouette chart, with a **Reload model** button that picks up a new `artifacts/` after a retrain
- Customer table: filter by segment, page through, look up a customer by ID (the result is pinned and highlighted at the top), export to CSV

### 8. Containers

| File | Builds |
|---|---|
| `Dockerfile` | The API image: `python:3.14-slim`, app code, dashboard and `artifacts/` |
| `Dockerfile.ci` | The CI image: same dependencies, plus Pytest and Ruff and the tests |
| `Dockerfile.mlflow` | The MLflow tracking server (SQLite backend) |

`compose.yaml` runs the stack:

| Service | Port | Notes |
|---|---|---|
| `api` | 8000 | The FastAPI app |
| `mlflow` | 5000 | Tracking server, data in a named volume |
| `prometheus` | 9090 | Scrapes the API, evaluates the alert rules |
| `grafana` | 3000 | Dashboard provisioned automatically (login `admin` / `admin` on first start) |

```bash
docker compose up -d --build
docker compose ps
docker compose down
```

### 9. CI/CD (Jenkins)

```mermaid
flowchart LR
    G["GitHub"] --> B["Build CI image"]
    B --> R["Ruff"]
    R --> P["Pytest"]
    P --> I["Build API image"]
    I --> D["Deploy container :8002"]
    D -.->|DEPLOY_TO_MINIKUBE| K["Roll out to Minikube"]
```

| Stage | What happens |
|---|---|
| Build CI Image | `Dockerfile.ci`, tagged with the build number |
| Code Quality - Ruff | `ruff check .` inside the CI image |
| Run Tests | `pytest` inside the CI image |
| Build Application Image | `Dockerfile`, tagged with the build number |
| Deploy Application | Replaces the `customer-segmentation-api-cd` container on port 8002 |
| Deploy to Minikube *(optional)* | Runs only when the `DEPLOY_TO_MINIKUBE` parameter is ticked: loads the image into Minikube, applies `kubernetes/`, sets the new image tag and waits for the rollout |

Every step runs inside Docker, so the Jenkins agent only needs Docker (plus `minikube` and `kubectl` for the optional stage).

### 10. Kubernetes (Minikube)

| Resource | Name | Purpose |
|---|---|---|
| Namespace | `customer-segmentation` | Keeps the project's resources together |
| ConfigMap | `customer-segmentation-config` | Environment variables |
| Deployment | `customer-segmentation-api` | One replica, 256–512 Mi memory, 0.1–0.5 CPU |
| Service | `customer-segmentation-api-service` | NodePort `30080` |

**Probes.** The *readiness* probe calls `/api/health`. If the model is missing it gets a 503, and the pod is taken out of the Service until it can serve. The *liveness* probe only checks that port 8000 is open, so a missing model does not cause an endless restart loop. The pod also carries `prometheus.io/*` annotations, so an in-cluster Prometheus can discover it.

```bash
minikube start --driver=docker --cpus=2 --memory=2048
docker build -t customer-segmentation-api:1.1 .
minikube image load customer-segmentation-api:1.1

kubectl apply -f kubernetes/namespace.yaml   # namespace first
kubectl apply -f kubernetes/
kubectl get all -n customer-segmentation

kubectl port-forward -n customer-segmentation service/customer-segmentation-api-service 8001:8000
# open http://localhost:8001
```

### 11. Monitoring and alerts

```mermaid
flowchart LR
    A["FastAPI /metrics"] -->|every 15 s| P["Prometheus"]
    P --> R["alerts.yml<br/>4 rules"]
    P --> G["Grafana dashboard"]
```

**Metrics exposed by the API:**

| Metric | Type | Meaning |
|---|---|---|
| `http_requests_total` | counter | Requests per endpoint, method and status class |
| `http_request_duration_highr_seconds` | histogram | Request latency |
| `process_resident_memory_bytes` | gauge | Memory used by the API |
| `segmentation_model_loaded` | gauge | 1 if a model is serving, 0 if not |
| `segmentation_model_info` | info | Model version, K and MLflow run id |
| `segmentation_segment_customers` | gauge | Customers per segment in the loaded model |
| `segmentation_predictions_total` | counter | `/api/predict` results per segment |

**Alert rules** (`monitoring/alerts.yml`, visible at <http://localhost:9090/alerts>):

| Alert | Fires when |
|---|---|
| `ApiDown` | Prometheus cannot scrape the API for 1 minute |
| `ModelNotLoaded` | The API runs without a model for 1 minute |
| `HighErrorRate` | More than 5% of requests return 5xx for 5 minutes |
| `HighLatency` | p95 latency is over 1 second for 5 minutes |

**Grafana.** The dashboard in `monitoring/grafana/provisioning/dashboards/` is loaded automatically when Grafana starts. It has API and model status, model version, memory, request rate per endpoint, p50 and p95 latency, error rate, predictions per segment and customers per segment.

![Grafana dashboard provisioned from the repo](docs/grafana.png)

### 12. Tests and code quality

```bash
pytest -q                                      # 89 tests
pytest --cov=. --cov-report=term-missing       # coverage
ruff check .                                   # lint
```

The tests use small synthetic data, so they need neither the Excel file nor an MLflow server, and they run in about two seconds. Every module except `train.py` is at 94–100% line coverage. `train.py` needs the real data and MLflow, so it is exercised end to end by `dvc repro` instead.

| File | Covers |
|---|---|
| `tests/test_data_pipeline.py` | Loading, cleaning, RFM and return-rate rules |
| `tests/test_clustering.py` | Scaling, K-Means, elbow, PCA, segment naming |
| `tests/test_model_loader.py` | Bundle validation and inference transforms |
| `tests/test_api.py` | Every endpoint, health status codes, prediction, metrics |

---

## Configuration

Set these as environment variables or in a `.env` file:

| Variable | Default | Used by |
|---|---|---|
| `DATA_PATH` | `online_retail_II.xlsx` | Training |
| `DEFAULT_K` | `4` | Training |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000` | Training |
| `CORS_ORIGINS` | `["*"]` | API (set it to your real origin before deploying publicly) |

---

## API reference

Full request and response schemas are generated from `schemas.py` at <http://localhost:8000/docs>.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/health` | Status, customers, K, model version, MLflow run id (503 if no model) |
| POST | `/api/refresh` | Reload `artifacts/` from disk |
| POST | `/api/predict` | Segment for a new customer's R, F, M and return rate |
| GET | `/api/clusters/summary` | Per-segment averages |
| GET | `/api/clusters/sizes` | Customers per segment |
| GET | `/api/clusters/pca` | PCA coordinates per customer |
| GET | `/api/clusters/elbow?k_min=&k_max=` | Inertia and silhouette per K |
| GET | `/api/customers?cluster=&limit=&offset=` | Customer list |
| GET | `/api/customers/{id}` | One customer |
| GET | `/metrics` | Prometheus metrics |

---

## Project structure

```text
customer-segmentation-rfm/
├── artifacts/                 # trained model bundle (committed, shipped in the image)
├── docs/                      # README images
├── kubernetes/                # namespace, configmap, deployment, service
├── monitoring/
│   ├── prometheus.yml         # scrape config
│   ├── alerts.yml             # alert rules
│   └── grafana/provisioning/
│       ├── datasources/       # Prometheus data source
│       └── dashboards/        # dashboard JSON + provider
├── static/chart.umd.js        # Chart.js, served locally
├── templates/dashboard.html   # the dashboard
├── tests/                     # 89 tests
├── data_pipeline.py           # Excel → clean → RFM + return rate
├── clustering.py              # scaling, K-Means, elbow, PCA, segment names
├── train.py                   # offline training + MLflow logging
├── model_loader.py            # load and validate the bundle, inference transforms
├── main.py                    # FastAPI app and metrics
├── schemas.py                 # request and response models
├── config.py                  # settings from env / .env
├── dvc.yaml, dvc.lock         # training pipeline
├── online_retail_II.xlsx.dvc  # dataset pointer
├── Dockerfile, Dockerfile.ci, Dockerfile.mlflow
├── compose.yaml
├── Jenkinsfile
├── requirements.txt           # API
└── requirements-mlops.txt     # API + MLflow, DVC, Pytest
```

---

## Roadmap

- Load the model from the MLflow Model Registry instead of `artifacts/`, with staging and production stages
- Move the DVC remote to shared storage (S3, GCS or Google Drive) so `dvc pull` works for everyone
- Retrain and compare automatically (for example a scheduled `dvc repro` in Jenkins)
- Watch for data and prediction drift (the per-segment metrics are a first step)
- Route alerts through Alertmanager (email or Slack)
- Prometheus and Grafana inside the cluster
- Authentication for the API

---

## Author

**Shahd Hassan**

Machine Learning | MLOps | DevOps

GitHub: [@shahdhassan17](https://github.com/shahdhassan17)
