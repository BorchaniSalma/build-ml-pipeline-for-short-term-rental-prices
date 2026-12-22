# Short-Term Rental Price Pipeline (NYC Airbnb)

[![data-check](https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices/actions/workflows/data-check.yml/badge.svg)](https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices/actions/workflows/data-check.yml)
[![gitleaks](https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices/actions/workflows/gitleaks.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.6-0194E2)
![Weights & Biases](https://img.shields.io/badge/W%26B-tracked-FFBE00)

This is a reusable MLflow + Weights & Biases pipeline that retrains a model to estimate nightly prices for short-term rentals in New York City every time a new batch of data arrives.

I built it as the second project of Udacity's **Machine Learning DevOps Engineer** Nanodegree. Udacity provided the starter code and the reusable components (see [Credits](#credits)). I wrote the cleaning step, the data tests, the training pipeline and the orchestration. The original assignment is kept in [docs/udacity-instructions.md](docs/udacity-instructions.md).

## Architecture

Each box is a separate MLflow project with its own conda environment. The steps pass data to each other only as versioned W&B artifacts, so any run can be traced back to the exact data and code that produced it.

```mermaid
flowchart LR
    raw[(sample1.csv /<br/>sample2.csv)] --> download
    download["download<br/><sub>components/get_data</sub>"] -->|sample.csv| clean
    clean["basic_cleaning<br/><sub>src/basic_cleaning</sub>"] -->|clean_data.csv| check
    check["data_check<br/><sub>src/data_check (pytest)</sub>"] --> split
    clean -->|clean_data.csv| split
    split["data_split<br/><sub>components/train_val_test_split</sub>"] -->|trainval_data.csv| train
    split -->|test_data.csv| test
    train["train_random_forest<br/><sub>src/train_random_forest</sub>"] -->|random_forest_model| test
    test["test_regression_model<br/><sub>run on the model tagged prod</sub>"]
```

`main.py` (Hydra + `mlflow.run`) chains the steps. All parameters are in [config.yaml](config.yaml).

## What each step does

| Step | What it does |
|---|---|
| `download` | Logs the raw CSV sample to W&B as `sample.csv` (`raw_data`). |
| `basic_cleaning` | Keeps prices between `etl.min_price` and `etl.max_price` (10 to 350 USD) and coordinates inside the NYC bounding box, and parses `last_review` as a date. The output is `clean_data.csv`. |
| `data_check` | Runs pytest on the cleaned data: the column names and their order, the known neighbourhood groups, the NYC boundaries, the row count (15k to 100k), the price range, and a KL-divergence check (threshold `0.2`) of the neighbourhood distribution against the `clean_data.csv:reference` artifact. |
| `data_split` | Splits off a test set (`test_size: 0.2`), stratified by `neighbourhood_group`. |
| `train_random_forest` | Builds a scikit-learn pipeline (ordinal encoding for `room_type`, one-hot encoding for `neighbourhood_group`, zero imputation for the numeric columns, days since the last review, and TF-IDF on the listing title with 15 features) followed by a `RandomForestRegressor`. It logs R² and MAE to W&B, a feature-importance plot, and the MLflow model `random_forest_model`. |
| `test_regression_model` | Scores the model tagged `prod` in W&B against the held-out test set. It is not part of `steps=all` and has to be run on purpose. |

## Tech stack

MLflow Projects · Weights & Biases (artifacts, runs, lineage) · Hydra · conda · scikit-learn · pandas · pytest · GitHub Actions · Ruff · pre-commit · gitleaks · Dependabot

## Results

- **W&B project:** https://wandb.ai/sborchan/nyc_airbnb <!-- TODO(Salma): check that the W&B project is public, or make it public, so recruiters can open it -->
- **Releases:** the tags [`1.0.0`, `1.0.1` and `1.0.2`](https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices/tags) mark the versions of the pipeline that were run.
- **Model metrics:** <!-- TODO(Salma): add the validation R² / MAE of the best run and the test-set R² / MAE of the model tagged `prod`, copied from W&B -->
- **Lineage graph:** <!-- TODO(Salma): add a screenshot of the W&B artifact graph for your own project, e.g. docs/wandb-lineage.png -->

## How to run

Prerequisites: conda and a W&B account.

```bash
conda env create -f environment.yml
conda activate nyc_airbnb_devs
wandb login            # paste your API key when asked

# whole pipeline (download -> basic_cleaning -> data_check -> data_split -> train_random_forest)
mlflow run .

# only some steps
mlflow run . -P steps=download,basic_cleaning

# override any value from config.yaml
mlflow run . -P steps=train_random_forest \
  -P hydra_options="modeling.random_forest.max_depth=10 modeling.max_tfidf_features=30"

# hyper-parameter sweep (Hydra multi-run)
mlflow run . -P steps=train_random_forest \
  -P hydra_options="modeling.max_tfidf_features=10,15,30 -m"

# after tagging the best model "prod" in W&B
mlflow run . -P steps=test_regression_model
```

Before you run `data_check` for the first time, tag one `clean_data.csv` version as `reference` in W&B, because the KL test compares new data against it.

To run a released version of the pipeline on new data straight from GitHub:

```bash
mlflow run https://github.com/BorchaniSalma/build-ml-pipeline-for-short-term-rental-prices.git \
  -v 1.0.2 -P hydra_options="etl.sample='sample2.csv'"
```

### Data tests without W&B

The data tests also accept local CSV paths. This is what CI does on every push:

```bash
pip install -r requirements-ci.txt
cd src/basic_cleaning && python -c "import pandas as pd; from run import clean_data; clean_data(pd.read_csv('../../components/get_data/data/sample1.csv'), 10, 350).to_csv('/tmp/clean.csv', index=False)"
cd ../data_check && pytest . -vv --csv /tmp/clean.csv --ref /tmp/clean.csv --kl_threshold 0.2 --min_price 10 --max_price 350
```

### Code quality

CI also runs Ruff (lint + format check) and a gitleaks secret scan; Dependabot keeps the GitHub Actions and `requirements-ci.txt` up to date. The Ruff settings are in `pyproject.toml` and skip the Udacity starter code (`components/`, `cookie-mlflow-step/`). The step dependencies stay in each step's `conda.yml`.

```bash
pip install pre-commit
pre-commit install          # runs Ruff, YAML checks and gitleaks before each commit
pre-commit run --all-files
```

The repository also has a Dev Container (`.devcontainer/`): open it in VS Code or Codespaces and the `nyc_airbnb_devs` conda environment is created for you.

## Project structure

```
├── main.py                     # Hydra entry point, chains the steps with mlflow.run
├── config.yaml                 # all pipeline parameters
├── MLproject, conda.yml        # top-level MLflow project
├── environment.yml             # development environment
├── pyproject.toml              # Ruff settings
├── .pre-commit-config.yaml     # Ruff, YAML checks, gitleaks
├── .devcontainer/              # Dev Container (miniconda)
├── components/                 # reusable steps from the Udacity starter
│   ├── get_data/               #   download + sample1.csv / sample2.csv
│   ├── train_val_test_split/
│   └── test_regression_model/
├── src/
│   ├── eda/                    # exploratory notebook
│   ├── basic_cleaning/         # cleaning step
│   ├── data_check/             # pytest data tests
│   └── train_random_forest/    # training pipeline
├── cookie-mlflow-step/         # cookiecutter template for new steps
├── .github/workflows/          # CI: Ruff, data_check on sample1.csv, gitleaks
├── .github/dependabot.yml      # Actions + CI requirements updates
└── docs/udacity-instructions.md
```

## What I'd do next

- Add unit tests for `clean_data` and the feature-engineering pipeline, next to the existing data tests.
- Upgrade `wandb` (the components still use 0.10/0.13) and use one shared environment for the steps that need the same packages.
- Point `main.components_repository` to this repository instead of Udacity's, so the whole pipeline is versioned in one place.

## Credits

- The starter code, the reusable components, the cookiecutter template and the NYC rental sample data (`sample1.csv`, `sample2.csv`) come from Udacity's [ML DevOps Engineer Nanodegree](https://github.com/udacity/build-ml-pipeline-for-short-term-rental-prices).

## License

See [LICENSE.txt](LICENSE.txt) (Udacity license for the educational content).
