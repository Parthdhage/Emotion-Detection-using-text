# Emotion Detection from Text

A Flask learning project that classifies an English sentence into one of six emotion labels using TF-IDF and XGBoost. It keeps the original fitted model and adds a maintainable training/evaluation workflow.

## Run locally

Use Python 3.10 or 3.11, create and activate a virtual environment, then:

```sh
python -m pip install -r requirements-dev.txt
python app.py
```

Open http://127.0.0.1:5000. The saved model, vectorizer and label encoder are loaded relative to app.py, so starting from another directory does not break paths. Only load pickle files from sources you trust.

## Train, evaluate, test

```sh
python train.py
python evaluate.py
python -m pytest -q
```

Training uses train.txt only, with 5,000 TF-IDF features and 300 XGBoost estimators (seed 42). It overwrites the three model artifacts. Evaluation loads saved artifacts and reports validation and test results separately in evaluation.json without fitting on either split. The original model is unweighted; no class-balancing improvement is claimed.

## Structure and limitations

- preprocessing.py is shared by training and serving.
- app.py validates input, rejects empty or unknown-vocabulary text, and renders a result.
- Untitled.ipynb preserves the original experiment; the scripts are the current reproducible entry points.
- The provided train/val/test files use text;label rows. The original repo did not establish upstream provenance or dataset terms; verify those before broader redistribution.

The model chooses among a fixed set of labels. Sarcasm, mixed emotions, unfamiliar language and domain changes can confuse it. It is not a psychological or medical assessment. Report per-class scores rather than treating overall accuracy as proof that every class works equally well.

See [change notes](docs/CHANGES.md) for a short explanation.

## JSON inference API

POST `/predict` with `{"text":"I feel happy today"}` and Content-Type `application/json`. The API shares the form's preprocessing and unknown-vocabulary check. It returns a label and uncalibrated model scores for all six classes (not probabilities of a person's feelings). Validation and test metrics remain those recorded in evaluation.json. Future experiments should compare class weighting and calibration on validation data only.

## Vercel deployment

Import this repository as a Flask project on Vercel. The deployed app uses the committed trusted model artifacts and local templates; training datasets and notebooks are excluded from the function bundle. No database or API key is required. Inference is a learning demo and must not be used for real-world assessments.

## Interactive showcase

Try example sentences, inspect the six-class score distribution, and review held-out evaluation. The UI uses the same saved classifier and vocabulary as the API, without external services.
