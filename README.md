# Iris Azure ML Classroom Project

A Python project that trains and saves two versioned Random Forest classifiers for the classic Iris dataset using scikit-learn and MLflow. It is designed for local experimentation and submission as an Azure Machine Learning command job.

## Models

| Version | Random Forest trees | Output |
| --- | ---: | --- |
| `v1` | 50 | `outputs/model-v1/` |
| `v2` | 100 | `outputs/model-v2/` |

Both models are trained on an 80/20 stratified split with a fixed random seed. Each MLflow model package includes the trained estimator and an inferred input signature.

### Input features

| Feature | Units |
| --- | --- |
| `sepal_length` | cm |
| `sepal_width` | cm |
| `petal_length` | cm |
| `petal_width` | cm |

### Predicted classes

| Label | Species |
| ---: | --- |
| `0` | Setosa |
| `1` | Versicolor |
| `2` | Virginica |

## Requirements

- Python 3.11
- Azure CLI and the Azure ML CLI extension, if running remotely
- An Azure Machine Learning workspace and compute cluster

The pinned local dependencies are:

- MLflow 2.17.2
- scikit-learn 1.5.2
- pandas 2.2.3
- NumPy 1.26.4

## Run locally

Create a virtual environment and install the dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Train both model versions:

```bash
python train.py
```

The script prints each model's test accuracy and writes the MLflow model directories under `outputs/`. The directory is recreated for each version when the script runs.

## Run on Azure Machine Learning

Install the Azure ML extension and sign in:

```bash
az extension add --name ml
az login
```

Set your Azure subscription, resource group, and workspace, then create the compute target referenced by [`train-job.yml`](train-job.yml):

```bash
az account set --subscription "<subscription-id>"
az ml compute create \
  --name iris-cpu \
  --type amlcompute \
  --size Standard_DS11_v2 \
  --min-instances 0 \
  --max-instances 2 \
  --resource-group "<resource-group>" \
  --workspace-name "<workspace-name>"
```

Submit the training job:

```bash
az ml job create \
  --file train-job.yml \
  --resource-group "<resource-group>" \
  --workspace-name "<workspace-name>"
```

Azure ML uses [`conda.yml`](conda.yml) to provision Python 3.11 and the pinned packages. Job results and model artifacts can be downloaded from the Azure ML Studio job overview.

## Test request format

[`request.json`](request.json) contains an example payload for an MLflow-compatible scoring service. The model expects the four Iris features in this order:

```json
{
  "input_data": {
    "columns": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
    "index": [0],
    "data": [[5.1, 3.5, 1.4, 0.2]]
  }
}
```

[`flowers.csv`](flowers.csv) provides the same three example records in CSV format. Replace the example values with measurements for new observations.

## Project structure

```text
.
├── train.py          # Splits the Iris data, trains both models, and saves MLflow packages
├── requirements.txt  # Python dependencies for local execution
├── conda.yml         # Azure ML environment specification
├── train-job.yml     # Azure ML command job definition
├── request.json      # Example scoring payload
├── flowers.csv       # Example input records
└── outputs/          # Generated model directories
    ├── model-v1/
    └── model-v2/
```

## License

No license has been specified for this project. All rights remain with the repository owner unless a license is added.
