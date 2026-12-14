# Customer Segmentation RFM — End-to-End MLOps Project

An end-to-end Machine Learning and MLOps project that segments customers using **RFM analysis and purchasing behavior**, exposes the results through a **FastAPI REST API and interactive dashboard**, and integrates experiment tracking, data versioning, containerization, CI/CD, Kubernetes deployment, and monitoring.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Dataset and Feature Engineering](#dataset-and-feature-engineering)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [API and Dashboard](#api-and-dashboard)
- [Docker and Docker Compose](#docker-and-docker-compose)
- [CI/CD with Jenkins](#cicd-with-jenkins)
- [Kubernetes Deployment](#kubernetes-deployment)
- [Monitoring with Prometheus and Grafana](#monitoring-with-prometheus-and-grafana)
- [Testing and Code Quality](#testing-and-code-quality)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [API Reference](#api-reference)
- [Future Improvements](#future-improvements)

---

## Project Overview

The project uses the **Online Retail II dataset** to analyze customer purchasing behavior and identify meaningful customer segments.

The segmentation process is based on:

- **Recency:** How recently a customer made a purchase.
- **Frequency:** How frequently a customer purchases.
- **Monetary:** How much a customer spends.
- **Return Rate:** The proportion of returned quantities relative to purchased quantities.

A K-Means clustering model groups customers into four segments. The trained model and its preprocessing components are saved as reusable artifacts and served through a FastAPI application.

The project also demonstrates an MLOps workflow covering data versioning, experiment tracking, automated testing, containerization, deployment, and monitoring.

## Key Features

### Machine Learning
- Customer-level RFM feature engineering.
- Return-rate behavioral feature.
- Log transformation and feature scaling.
- K-Means clustering.
- Cluster profiling and business-oriented segment labels.
- Elbow evaluation and Silhouette Score.
- PCA dimensionality reduction for visualization.
- Reusable model artifacts and training metadata.

### MLOps
- DVC for dataset versioning.
- MLflow for experiment tracking and artifact logging.
- Docker for application containerization.
- Jenkins pipeline for CI/CD automation.
- Kubernetes deployment using Minikube.
- Prometheus metrics collection.
- Grafana monitoring dashboards.

### Application
- FastAPI REST API.
- Interactive dashboard built with HTML and Chart.js.
- Customer lookup and searchable customer data.
- Cluster summaries and visualizations.
- API health and metrics endpoints.

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, K-Means, PCA |
| API Development | FastAPI, Uvicorn |
| Dashboard | HTML, JavaScript, Chart.js |
| Experiment Tracking | MLflow |
| Data Versioning | DVC |
| Containerization | Docker, Docker Compose |
| CI/CD | Jenkins, GitHub |
| Orchestration | Kubernetes, Minikube |
| Monitoring | Prometheus, Grafana |
| Testing | Pytest, HTTPX |
| Code Quality | Ruff |
| Model Persistence | Joblib, JSON |

---

## System Architecture

The project is organized into four main layers:

1. **Data and ML Layer:** Processes the retail dataset, engineers customer features, trains the clustering model, and saves model artifacts.
2. **Application Layer:** Loads the trained artifacts and serves customer segmentation results through FastAPI and an interactive dashboard.
3. **MLOps and Deployment Layer:** Tracks experiments, versions data, builds Docker images, and automates application testing and deployment.
4. **Monitoring Layer:** Exposes API metrics to Prometheus and visualizes application health and performance in Grafana.

### High-Level Architecture

```mermaid
flowchart TB
    A["Online Retail II Dataset"] --> B["Data Processing"]
    B --> C["RFM + Return Rate Features"]
    C --> D["K-Means Training"]
    D --> E["Model Evaluation"]
    E --> F["Model Artifacts"]
    F --> G["FastAPI Application"]

    G --> H["REST API"]
    G --> I["Interactive Dashboard"]

    J["DVC"] -. "Dataset Versioning" .-> A
    K["MLflow"] -. "Experiment Tracking" .-> D

    L["Docker"] --> G
    M["Jenkins CI/CD"] --> L
    N["Kubernetes / Minikube"] --> G

    G --> O["Prometheus"]
    O --> P["Grafana"]
```

---

## Machine Learning Workflow

The machine learning pipeline transforms transactional retail data into customer-level behavioral features and applies unsupervised learning to identify customer segments.

### Training Workflow

```mermaid
flowchart TD
    A["Online Retail II Dataset"] --> B["Load Dataset"]
    B --> C["Data Cleaning"]
    C --> D["Customer-Level Aggregation"]
    D --> E["RFM Feature Engineering"]
    E --> F["Calculate Return Rate"]
    F --> G["Feature Validation"]
    G --> H["Log Transformation"]
    H --> I["StandardScaler"]
    I --> J["K-Means Clustering"]

    J --> K["Cluster Profiling"]
    K --> L["Business Segment Labels"]

    J --> M["Silhouette Score"]
    J --> N["Inertia"]
    J --> O["Elbow Evaluation"]

    I --> P["PCA - 2 Components"]
    J --> Q["Save Model Artifacts"]

    L --> Q
    M --> R["Training Metadata"]
    N --> R
    O --> R
    P --> R
    Q --> R

    R --> S["MLflow Logging"]
```

### Data Versioning

DVC is used to track the dataset version independently of the Git repository.

The dataset is referenced through a `.dvc` tracking file, while the actual data is stored in the configured DVC remote.

This keeps large dataset files out of normal Git version control.

---

## Dataset and Feature Engineering

**Dataset:** Online Retail II

The dataset contains historical retail transactions used to analyze customer purchasing patterns.

### Engineered Features

| Feature | Description |
|---|---|
| Recency | Number of days since the customer's latest purchase |
| Frequency | Number of customer transactions |
| Monetary | Total monetary value of customer purchases |
| Return Rate | Customer return behavior based on returned and purchased quantities |

### Preprocessing

The training pipeline performs:

1. Data loading and cleaning.
2. Customer-level aggregation.
3. RFM feature calculation.
4. Return-rate calculation.
5. Feature validation.
6. `log1p` transformation.
7. Standardization using `StandardScaler`.

The preprocessing components are saved alongside the trained model so that the application can reuse the same transformations.

---

## Model Training and Evaluation

The project uses **K-Means clustering** with four clusters by default.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | K-Means |
| Number of Clusters | 4 |
| Random State | 42 |
| Feature Transformation | log1p |
| Feature Scaling | StandardScaler |
| Dimensionality Reduction | PCA |
| PCA Components | 2 |

### Evaluation Metrics

- **Silhouette Score:** Measures how well-separated the resulting clusters are.
- **Inertia:** Measures the within-cluster sum of squared distances.
- **Elbow Evaluation:** Compares clustering inertia across different values of K.
- **PCA Explained Variance:** Measures how much variance is represented by the two visualization components.

### Training Artifacts

The training pipeline saves reusable artifacts, including:

| Artifact | Purpose |
|---|---|
| `kmeans.joblib` | Trained K-Means model |
| `scaler.joblib` | Fitted feature scaler |
| `pca.joblib` | Fitted PCA transformer |
| `segmented.joblib` | Customer segmentation results |
| `segment_mapping.json` | Cluster-to-segment mapping |
| `elbow.json` | Elbow evaluation results |
| `metadata.json` | Dataset fingerprint, model configuration, evaluation metrics, and environment information |

The `artifacts/` directory is generated by the training pipeline and is required by the application image.

---

## MLflow Experiment Tracking

MLflow is used to track model training experiments and preserve their results.

The training script connects to the MLflow tracking server and creates or uses the experiment:

`customer-segmentation-rfm`

### Logged Parameters

- Clustering algorithm.
- Number of clusters.
- Feature names.
- Preprocessing configuration.
- Random state.

### Logged Metrics

- Silhouette Score.
- Inertia.
- Number of customers.
- PCA explained variance for PC1 and PC2.

### Logged Tags

- Model name and version.
- Dataset SHA256 fingerprint.
- Algorithm name.

### Logged Artifacts

The complete generated `artifacts/` directory is logged under:

`model_artifacts`

This allows experiments to be compared and their associated model artifacts to be inspected.

---

## API and Dashboard

The FastAPI application loads the saved model artifacts and provides endpoints for accessing customer segmentation results.

### Dashboard

The interactive dashboard provides:

- Customer and segmentation KPIs.
- Cluster size visualization.
- Cluster profiles.
- PCA-based customer visualization.
- Elbow evaluation chart.
- Searchable and sortable customer table.
- Customer-level information.

The dashboard uses Chart.js for visualizations.

### API Architecture

```mermaid
flowchart TD
    A["User / Browser"] --> B["FastAPI Application"]

    B --> C["Model Loader"]
    C --> D["K-Means Model"]
    C --> E["Scaler"]
    C --> F["PCA Model"]
    C --> G["Saved Metadata"]

    B --> H["REST API Endpoints"]
    B --> I["Dashboard Route"]

    H --> J["Cluster Information"]
    H --> K["Customer Information"]
    H --> L["Health Check"]
    H --> M["Prometheus Metrics"]

    I --> N["HTML + JavaScript"]
    N --> O["Chart.js Visualizations"]
```

---

## Docker and Docker Compose

Docker is used to package the API and its required dependencies into a reproducible container image.

The application image:
- Uses a Python slim base image.
- Installs the dependencies from `requirements.txt`.
- Copies the application source code.
- Copies the dashboard templates and static assets.
- Copies the trained model artifacts.
- Exposes port `8000`.
- Runs the application using Uvicorn.

### Build the API Image

Make sure the model artifacts have been generated before building the application image.

```bash
docker build -t customer-segmentation-api:1.1 .
```

### Run the API Container

```bash
docker run -d \
  --name customer-segmentation-api \
  -p 8000:8000 \
  customer-segmentation-api:1.1
```

### Docker Compose Services

The Compose configuration defines the following services:

| Service | Purpose | Port |
|---|---|---|
| API | FastAPI application | 8000 |
| MLflow | Experiment tracking server | 5000 |
| Prometheus | Metrics collection | 9090 |
| Grafana | Monitoring dashboards | 3000 |

Persistent Docker volumes are configured for MLflow, Prometheus, and Grafana data.

Start the services:

```bash
docker compose up -d --build
```

Check their status:

```bash
docker compose ps
```

Stop the services:

```bash
docker compose down
```

---

## CI/CD with Jenkins

Jenkins automates the application build, code-quality checks, tests, and Docker-based deployment.

The pipeline is integrated with the GitHub repository and uses the `mlops-development` branch.

### Jenkins Pipeline Workflow

```mermaid
flowchart TD
    A["GitHub Repository"] --> B["Jenkins Pipeline Trigger"]
    B --> C["Build CI Docker Image"]
    C --> D["Ruff Code Quality Check"]
    D --> E["Run Pytest"]
    E --> F["Build Application Docker Image"]
    F --> G["Deploy Application Container"]
    G --> H["Application Available on Port 8002"]

    D -->|Failure| X["Pipeline Failure"]
    E -->|Failure| X
    F -->|Failure| X
```

### Pipeline Stages

| Stage | Description |
|---|---|
| Build CI Image | Builds the dedicated CI image using `Dockerfile.ci` |
| Code Quality - Ruff | Runs Ruff against the project |
| Run Tests | Executes the Pytest test suite |
| Build Application Image | Builds the application Docker image |
| Deploy Application | Replaces and starts the application container |

### Jenkins Deployment

The current Jenkins deployment stage runs the application as a Docker container.

The container is exposed on:

`http://localhost:8002`

**Important:** This Jenkins deployment is Docker-based. The Minikube Kubernetes deployment described below is a separate deployment workflow.

---

## Kubernetes Deployment

The application is also deployed separately to a local Kubernetes cluster using Minikube.

### Kubernetes Resources

| Resource | Name | Purpose |
|---|---|---|
| Namespace | `customer-segmentation` | Isolates project resources |
| ConfigMap | `customer-segmentation-config` | Stores application environment configuration |
| Deployment | `customer-segmentation-api` | Manages the API Pod |
| Service | `customer-segmentation-api-service` | Exposes the API through NodePort |

### Kubernetes Architecture

```mermaid
flowchart TD
    A["Minikube Cluster"] --> B["Namespace: customer-segmentation"]
    B --> C["ConfigMap"]
    B --> D["Deployment"]

    D --> E["Customer Segmentation API Pod"]
    C --> E

    E --> F["Readiness Probe"]
    E --> G["Liveness Probe"]

    H["NodePort Service :30080"] --> E
    I["Local Port Forwarding"] --> H
    J["Local Client"] --> I
```

### Deployment Configuration

The Kubernetes Deployment includes:

- One API replica.
- Container port `8000`.
- Environment variables from a ConfigMap.
- CPU and memory requests and limits.
- Readiness and liveness HTTP probes using `/api/health`.

The Service exposes the application through NodePort `30080`.

### Deployment Steps

Start Minikube:

```bash
minikube start --driver=docker --cpus=2 --memory=2048 --disk-size=10g
```

Load the locally built image:

```bash
minikube image load customer-segmentation-api:1.1
```

Apply the namespace first:

```bash
kubectl apply -f kubernetes/namespace.yaml
```

Wait until the namespace is active:

```bash
kubectl get namespaces
```

Apply the remaining resources:

```bash
kubectl apply -f kubernetes/configmap.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

Check the deployment:

```bash
kubectl get all -n customer-segmentation
```

Check Pod status:

```bash
kubectl get pods -n customer-segmentation
```

### Access the Application

Port-forward the Kubernetes Service:

```bash
kubectl port-forward \
  -n customer-segmentation \
  service/customer-segmentation-api-service \
  8001:8000
```

Then open:

`http://localhost:8001`

Health check:

```bash
curl http://localhost:8001/api/health
```

---

## Monitoring with Prometheus and Grafana

The project integrates Prometheus and Grafana to monitor the FastAPI application.

### Monitoring Architecture

```mermaid
flowchart LR
    A["FastAPI Application"] --> B["/metrics Endpoint"]
    B --> C["Prometheus"]
    C --> D["Grafana Data Source"]
    D --> E["Grafana Dashboard"]

    E --> F["API Health"]
    E --> G["API Request Rate"]
    E --> H["API Latency"]
    E --> I["API Memory Usage"]
```

### Prometheus

FastAPI metrics are exposed through:

`/metrics`

The application uses `prometheus-fastapi-instrumentator` to instrument HTTP requests.

Prometheus is configured to scrape the API every 15 seconds.

The scrape target is:

`api:8000`

The metrics endpoint is excluded from the OpenAPI schema.

### Grafana

Grafana uses Prometheus as its data source.

The monitoring dashboard contains four panels:

| Panel | Visualization | Purpose |
|---|---|---|
| API Health | Stat | Displays API health status |
| API Request Rate | Time series | Tracks incoming request rate |
| API Latency | Time series | Tracks API response latency |
| API Memory Usage | Stat | Displays application memory usage |

### Monitoring URLs

| Service | URL |
|---|---|
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` |
| API Metrics | `http://localhost:8000/metrics` |

---

## Testing and Code Quality

The project includes automated tests using Pytest and HTTPX.

### Test Coverage

- Unit and application tests.
- API endpoint testing.
- Validation of application behavior.
- Synthetic test data for isolated testing.

Previously executed test results:

- **73 tests passed**
- **Approximately 99% code coverage**
- Ruff checks completed successfully.

### Run Tests

```bash
pytest -v
```

### Run Tests with Coverage

```bash
pytest --cov=. --cov-report=term-missing
```

### Run Ruff

```bash
ruff check .
```

---

## Project Structure

```text
customer-segmentation-rfm/
│
├── artifacts/
│   ├── kmeans.joblib
│   ├── scaler.joblib
│   ├── pca.joblib
│   ├── segmented.joblib
│   ├── segment_mapping.json
│   ├── elbow.json
│   └── metadata.json
│
├── data/
│
├── kubernetes/
│   ├── namespace.yaml
│   ├── configmap.yaml
│   ├── deployment.yaml
│   └── service.yaml
│
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       └── provisioning/
│           └── datasources/
│               └── prometheus.yml
│
├── static/
│   └── chart.umd.js
│
├── templates/
│   └── dashboard.html
│
├── tests/
│
├── clustering.py
├── config.py
├── data_pipeline.py
├── main.py
├── model_loader.py
├── schemas.py
├── train.py
│
├── Dockerfile
├── Dockerfile.ci
├── Dockerfile.mlflow
├── compose.yaml
├── Jenkinsfile
│
├── requirements.txt
├── requirements-mlops.txt
├── online_retail_II.xlsx.dvc
├── .dvc/
├── .gitignore
└── README.md
```

*The tree highlights the main project components. Generated artifacts, local data, virtual environments, and other ignored files may not be present in a fresh Git clone.*

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/shahdhassan17/customer-segmentation-rfm.git

cd customer-segmentation-rfm
```

### 2. Create a Virtual Environment

Python 3.12 is a suitable environment for local development.

```bash
python3.12 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

Install the application dependencies:

```bash
pip install -r requirements.txt
```

Install the additional MLOps dependencies:

```bash
pip install -r requirements-mlops.txt
```

### 4. Retrieve the Dataset

The dataset is tracked using DVC.

If the configured DVC remote is accessible:

```bash
dvc pull
```

The dataset should be available at the path expected by the project configuration.

### 5. Start MLflow

Start the MLflow tracking server using the project's configured tracking database and artifact storage.

The training script expects the MLflow tracking server at:

`http://127.0.0.1:5000`

Make sure the server is running before starting a training run.

### 6. Train the Model

```bash
python train.py
```

To specify the number of clusters:

```bash
python train.py --k 4
```

The training process generates the model artifacts required by the API and Docker image.

---

## Running the Application

### Run Locally

After generating the model artifacts:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open the dashboard:

`http://localhost:8000`

Open the interactive API documentation:

`http://localhost:8000/docs`

Check API health:

```bash
curl http://localhost:8000/api/health
```

### Run with Docker Compose

After ensuring the required model artifacts are available:

```bash
docker compose up -d --build
```

Inspect the running services:

```bash
docker compose ps
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Interactive dashboard |
| GET | `/api/health` | Application health check |
| POST | `/api/refresh?k=` | Refresh segmentation using the requested cluster count |
| GET | `/api/clusters/summary` | Cluster summary and profiles |
| GET | `/api/clusters/sizes` | Number of customers in each cluster |
| GET | `/api/clusters/pca` | PCA visualization data |
| GET | `/api/clusters/elbow` | Elbow evaluation data |
| GET | `/api/customers/{id}` | Retrieve a specific customer |
| GET | `/api/customers` | Retrieve customer records |
| GET | `/metrics` | Prometheus metrics |

Interactive API documentation:

`http://localhost:8000/docs`

---

## Future Improvements

Potential next steps for extending the project:

- Add automated model retraining.
- Integrate a model registry and model promotion workflow.
- Automate Kubernetes deployment from Jenkins.
- Add Kubernetes-based monitoring and alerting.
- Introduce API authentication and authorization.
- Add model and data drift detection.
- Improve segmentation stability with business-defined RFM thresholds.
- Add automated DVC data retrieval to the CI/CD workflow.
- Add deployment screenshots and a recorded project demonstration.

---

## Author

**Shahd Hassan**

Machine Learning | MLOps | DevOps

GitHub: [@shahdhassan17](https://github.com/shahdhassan17)

---

*This project demonstrates an end-to-end machine learning workflow, from transactional data processing and customer segmentation to API development, experiment tracking, containerization, CI/CD, Kubernetes deployment, and application monitoring.*
