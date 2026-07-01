# Wine Quality Prediction — End-to-End ML with MLflow 🍷

An end-to-end machine learning pipeline that predicts **red wine quality scores** from physicochemical properties using ElasticNet regression. The project demonstrates a production-grade ML workflow — from data ingestion through model evaluation — with experiment tracking via MLflow, a Flask web app for serving predictions, and a fully automated CI/CD pipeline deploying to AWS EC2 via Docker and GitHub Actions.

---

## Problem Statement

Wine quality assessment has traditionally relied on subjective sensory evaluation by human experts — a process that is expensive, time-consuming, and inherently inconsistent. This project tackles that challenge by building a predictive model that estimates wine quality (scored 3–8) from 11 measurable physicochemical properties such as acidity, sugar content, and alcohol level.

**Why it matters:** Winemakers and quality-control teams can use this model to get rapid, objective quality estimates during production, enabling earlier interventions, reducing reliance on panel tastings, and ensuring more consistent product standards across batches.

---

## Key Implementation Steps

1. **Update configuration files** — Define all paths, URLs, and hyperparameters in `config/config.yaml` and the schema in `schema.yaml`.
2. **Define entity dataclasses** — Create typed configuration entities (e.g., `DataIngestionConfig`, `ModelTrainerConfig`) that map directly from YAML.
3. **Build pipeline components** — Implement each stage (ingestion, validation, transformation, training, evaluation) as a self-contained component class.
4. **Wire the training pipeline** — Orchestrate the five stages sequentially via `main.py`, with each stage reading its config and executing independently.
5. **Serve predictions via Flask** — Expose a web interface and REST endpoints through `app.py` for real-time inference.
6. **Track experiments with MLflow** — Log parameters, metrics, and model artifacts to a local or remote (DagsHub) MLflow tracking server.
7. **Deploy with Docker & CI/CD** — Containerize the application and automate deployment to AWS EC2 via GitHub Actions pushing to Amazon ECR.

---

## Challenges We Faced

- **Managing MLflow tracking URIs across environments** — Switching between a local MLflow server during development and DagsHub's remote tracking in production required careful handling of environment variables (`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`). A misconfigured URI would silently log to the wrong place or fail entirely.

- **Ensuring schema validation catches data drift** — The validation stage compares incoming column names against `schema.yaml`, but subtle drift (e.g., a renamed column or an added feature) could slip through if the check only verifies column presence without also validating data types or value ranges. Designing a validation step that is strict enough to catch real issues without being so brittle that it blocks routine updates was a real balancing act.

- **Train/test split reproducibility** — Without a fixed random seed, the 75/25 split produces different partitions on each run, making metric comparisons across experiments unreliable. We had to ensure the split was deterministic so that MLflow experiment comparisons were meaningful.

- **Bridging notebook experimentation and production pipeline** — Initial prototyping happened in Jupyter notebooks (`research/`), but translating that ad-hoc code into a modular, config-driven pipeline required significant restructuring. Notebooks encourage inline constants and monolithic cells; production code demands parameterised components, error handling, and logging.

- **Config-driven architecture complexity** — While the YAML → dataclass entity → component pattern provides excellent separation of concerns, it introduces a learning curve. Every new parameter requires updates in three places (YAML config, entity class, component class), and misalignment between any of them causes runtime errors that can be hard to trace.

- **Python version vs. pinned dependency breakage** — Pinning `mlflow==2.2.2` worked on Python 3.8, but broke entirely on Python 3.13 because its transitive dependency `pyarrow` tried to build from source and failed (`pkg_resources` was removed from the standard library in 3.12+). Resolving this required dropping the version pin and upgrading to the latest mlflow.

- **Remote MLflow model registry failing silently** — When `MLFLOW_TRACKING_URI` pointed to DagsHub but no authentication credentials were set, the pipeline ran through all 5 stages successfully until the very last call — `registered_model_name` — which returned a 403 and crashed the entire run. We had to add a `try/except` fallback so the model is logged locally when the remote registry is unreachable.

- **Subtle typos hiding in class names** — The original codebase had a class named `DataValiadtion` (missing a 't'). Because Python doesn't enforce spelling, this never raised an error — it only caused confusion when reading the code or searching for the class. A reminder that code review and consistent naming conventions matter.

---

## What We Learned

- **Experiment tracking is non-negotiable** — MLflow's ability to log every run's parameters, metrics, and artifacts transformed how we iterated. Instead of guessing which hyperparameters produced which results, we had a complete, searchable history. This alone justified the setup overhead.

- **Config-driven pipelines pay off at scale** — Centralising all configuration in YAML files and mapping them to typed dataclasses eliminated scattered magic numbers, made the pipeline reproducible, and allowed us to change hyperparameters or file paths without touching component code.

- **The gap between prototyping and production is larger than expected** — A working notebook is only about 30% of the way to a deployable system. Modular packaging, error handling, logging, schema validation, containerisation, and CI/CD together account for the other 70%.

- **Modular component design enables independent testing** — By encapsulating each pipeline stage in its own class with a clear interface, we could test, debug, and replace individual stages without affecting the rest of the pipeline.

- **Data validation is a first-class concern** — Validating the schema before training prevents silent model degradation. Catching a missing or renamed column early is far cheaper than debugging a poorly performing model downstream.

- **Don't pin old dependency versions without CI** — Locking `mlflow==2.2.2` created a time bomb that exploded on a newer Python runtime. Lesson: either test pinned versions across Python versions in CI, or use loose lower bounds (`mlflow>=2.2`) and let pip resolve compatibility.

- **Always add graceful fallbacks for external services** — External APIs (DagsHub, cloud model registries) can be down, misconfigured, or require auth you don't have locally. Wrapping those calls in `try/except` with a local fallback ensures the pipeline still completes and produces usable artifacts.

- **Self-bootstrapping pipelines save onboarding time** — Adding `ensure_data_ready()` to auto-download and extract the dataset if missing meant the pipeline works out-of-the-box with a single `python main.py`. No manual "download this ZIP, extract to this folder" step — reducing friction for anyone cloning the repo.

---

## Project Structure

```
├── .github/
│   └── workflows/
│       └── main.yaml              # CI/CD pipeline (GitHub Actions → ECR → EC2)
├── config/
│   └── config.yaml                # Central configuration (paths, URLs, params)
├── research/                      # Exploration notebooks (prototyping)
├── src/mlProject/
│   ├── components/
│   │   ├── data_ingestion.py      # Downloads & extracts dataset (auto-fetch)
│   │   ├── data_validation.py     # Validates schema against schema.yaml
│   │   ├── data_transformation.py # Train/test split
│   │   ├── model_trainer.py       # ElasticNet training
│   │   └── model_evaluation.py    # RMSE, MAE, R² + MLflow logging
│   ├── config/
│   │   └── configuration.py       # Reads YAML, builds entity configs
│   ├── entity/
│   │   └── config_entity.py       # Typed dataclass definitions
│   ├── pipeline/
│   │   └── prediction.py          # Inference pipeline for Flask
│   └── utils/
│       └── common.py              # Helpers (read_yaml, create_dirs, save_json)
├── templates/
│   ├── index.html                 # Prediction form (dark glassmorphism UI)
│   └── results.html               # Prediction result display
├── app.py                         # Flask application (4 routes)
├── main.py                        # Pipeline orchestrator (calls components directly)
├── params.yaml                    # Model hyperparameters
├── schema.yaml                    # Expected dataset schema
├── Dockerfile                     # Container definition (Python 3.10 slim)
├── setup.py                       # Package setup
└── requirements.txt               # Python dependencies (9 packages)
```

---

## Tech Stack

| Library / Tool     | Purpose                                              |
| ------------------ | ---------------------------------------------------- |
| Python 3.10+       | Core language                                        |
| scikit-learn       | ElasticNet regression model, train/test split        |
| pandas             | Data loading and manipulation                        |
| MLflow             | Experiment tracking, model registry, metric logging  |
| Flask              | Web application and REST API                         |
| DagsHub            | Remote MLflow tracking server                        |
| Docker             | Application containerisation                         |
| GitHub Actions     | CI/CD automation                                     |
| AWS ECR / EC2      | Docker image registry and production deployment      |
| PyYAML / joblib    | YAML config parsing and model serialisation          |

---

## Dataset

The dataset is the **UCI Wine Quality** dataset (red wine variant), containing 1,599 samples with 11 physicochemical input features and one quality score target.

| Feature                  | Type  | Description                                          |
| ------------------------ | ----- | ---------------------------------------------------- |
| fixed acidity            | float | Tartaric acid concentration (g/dm³)                  |
| volatile acidity         | float | Acetic acid concentration (g/dm³)                    |
| citric acid              | float | Citric acid concentration (g/dm³)                    |
| residual sugar           | float | Remaining sugar after fermentation (g/dm³)           |
| chlorides                | float | Sodium chloride concentration (g/dm³)                |
| free sulfur dioxide      | float | Free SO₂ (mg/dm³)                                   |
| total sulfur dioxide     | float | Total SO₂ (mg/dm³)                                  |
| density                  | float | Density of the wine (g/cm³)                          |
| pH                       | float | pH level (0–14 scale)                                |
| sulphates                | float | Potassium sulphate concentration (g/dm³)             |
| alcohol                  | float | Alcohol content (% vol)                              |
| **quality** *(target)*   | int   | Sensory quality score (3–8)                          |

---

## ML Pipeline

### Stage 1 — Data Ingestion

Downloads the wine quality dataset as a ZIP archive from a GitHub-hosted URL, extracts the CSV file, and stores it in the configured `artifacts/data_ingestion/` directory.

### Stage 2 — Data Validation

Reads the extracted CSV and validates that all column names match the expected schema defined in `schema.yaml`. Writes a validation status flag (`True`/`False`) to a status file, which downstream stages can check before proceeding.

### Stage 3 — Data Transformation

Splits the validated dataset into training (75%) and test (25%) sets. The resulting CSVs are saved to `artifacts/data_transformation/` for consumption by the trainer and evaluator.

### Stage 4 — Model Training

Trains a **scikit-learn ElasticNet** regression model with `alpha=0.2` and `l1_ratio=0.1` on the training split. The trained model is serialised via joblib to `artifacts/model_trainer/model.joblib`.

### Stage 5 — Model Evaluation

Loads the trained model, generates predictions on the test set, and computes three metrics:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of Determination)

All metrics and model parameters are logged to the configured MLflow tracking server.

---

## Getting Started

### Prerequisites

- Python 3.8+
- Conda (recommended) or virtualenv
- Git

### Installation

```bash
# Clone the repository
git clone https://github.com/thegreatone9/End-to-end-Machine-Learning-Project-with-MLflow.git
cd End-to-end-Machine-Learning-Project-with-MLflow

# Create and activate a conda environment
conda create -n mlproj python=3.8 -y
conda activate mlproj

# Install dependencies
pip install -r requirements.txt
```

### Run the Application

```bash
python app.py
```

Open your browser and navigate to **http://localhost:8080**.

Use the `/train` route to trigger the full training pipeline, then submit feature values on the home page to get a quality prediction.

---

## API Endpoints

| Route      | Method | Description                                              |
| ---------- | ------ | -------------------------------------------------------- |
| `/`        | GET    | Serves the prediction form (dark glassmorphism UI)       |
| `/train`   | GET    | Triggers the full 5-stage training pipeline               |
| `/predict` | POST   | Accepts 11 features, returns predicted quality score      |
| `/metrics` | GET    | Returns the latest evaluation metrics as JSON             |

---

## MLflow Tracking

### Local UI

After running the pipeline, launch the MLflow dashboard:

```bash
mlflow ui
```

Open **http://localhost:5000** to browse runs, compare metrics, and inspect logged artifacts.

### Remote Tracking with DagsHub

To log experiments to DagsHub, set the following environment variables before running the pipeline:

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<your-username>/<your-repo>.mlflow
export MLFLOW_TRACKING_USERNAME=<your-username>
export MLFLOW_TRACKING_PASSWORD=<your-token>
```

Once configured, all runs will appear in your DagsHub repository's MLflow tab, enabling team-wide experiment visibility and comparison.

---

## Docker

### Build the Image

```bash
docker build -t wine-quality-prediction .
```

### Run the Container

```bash
docker run -p 8080:8080 wine-quality-prediction
```

The application will be available at **http://localhost:8080**.

---

## CI/CD

The project includes a GitHub Actions workflow (`.github/workflows/main.yaml`) that automates the build-and-deploy cycle:

1. **Build** — Checks out the repository, builds the Docker image, and pushes it to **Amazon ECR**.
2. **Deploy** — SSHs into the target **AWS EC2** instance, pulls the latest image from ECR, and restarts the container.

Required GitHub Secrets for the workflow:

| Secret                    | Description                        |
| ------------------------- | ---------------------------------- |
| `AWS_ACCESS_KEY_ID`       | IAM access key                     |
| `AWS_SECRET_ACCESS_KEY`   | IAM secret key                     |
| `AWS_REGION`              | AWS region (e.g., `us-east-1`)     |
| `AWS_ECR_LOGIN_URI`       | ECR registry URI                   |
| `ECR_REPOSITORY_NAME`     | ECR repository name                |
| `EC2_HOST`                | EC2 instance public IP / hostname  |
| `EC2_SSH_KEY`             | Private SSH key for EC2 access     |

---

*An end-to-end ML engineering project — from raw data to deployed prediction service.*
