# Formula 1 Pit Stop Prediction

Binary classification project: predict whether a Formula 1 driver will pit on the **next lap** (`PitNextLap`: 0 = no, 1 = yes).
The evaluation metric is **ROC-AUC**. The project is planned as 10 incremental submissions.

## Project structure

```text
F1-Pit-Stop-Prediction/
├── data/                  # train.csv, test.csv, sample_submission.csv (added manually, not committed)
├── notebooks/             # submission_XX.ipynb
├── submissions/           # submission_XX.csv (id, PitNextLap probabilities)
├── models/                # saved CatBoost models (.cbm)
├── results/               # experiment results (.json)
├── src/                   # reusable code (later submissions)
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate     macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Add `train.csv`, `test.csv` and `sample_submission.csv` to `data/`, then open `notebooks/submission_01.ipynb` and choose **Run All**.
If a file is missing, the notebook stops with a message naming that file.

## Submissions

| # | Notebook | Model | Validation | Validation ROC-AUC |
|---|----------|-------|------------|--------------------|
| 01 | `notebooks/submission_01.ipynb` | CatBoost baseline (CPU, early stopping) | Stratified 80/20 random split | see `results/submission_01_results.json` after running |
