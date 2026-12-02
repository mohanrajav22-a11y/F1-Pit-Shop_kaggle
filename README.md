# Formula 1 Pit Stop Prediction

Binary classification project predicting whether a Formula 1 driver will make a pit stop on the **next lap** (`PitNextLap`: `0` = no pit, `1` = pit).
The evaluation metric is **ROC-AUC**, developed across 10 incremental experiments (`submission_01` through `submission_10_final`).

---

## Project Objective & Dataset

- **Objective:** Predict `PitNextLap` probabilities in `[0, 1]` from per-lap race telemetry, tyre state, stint metadata, driver, and circuit features.
- **Evaluation Metric:** ROC-AUC (with Accuracy, Precision, Recall, and F1-Score tracked alongside).
- **Datasets (placed manually in `data/`):**
  - `data/train.csv`: `439,140` rows × `16` columns (2022–2025 seasons, `104` unique `(Year, Race)` groups).
  - `data/test.csv`: `188,165` rows × `15` columns (`58,160` rows = `30.9%` from season `2023`).
  - `data/sample_submission.csv`: `188,165` rows × `2` columns (`id,PitNextLap`).
- **2023 Regime Anomaly Note:** In `train.csv`, `Year == 2023` has a `0.96%` `PitNextLap` positive rate (`1,308` positives across `136,147` rows) compared to `2022` (`26.65%`), `2024` (`29.53%`), and `2025` (`28.44%`). All `2023` rows are preserved unmodified and explicitly modeled with an engineered `Is_2023` indicator feature.

---

## Submissions 01–10 Progression

> [!NOTE]
> Random 80/20 splits allow laps from the same race to appear in both train and validation, inflating ROC-AUC by ~0.015–0.016 relative to unseen-race validation. Starting in Submission 08, **Race-Based Group validation** (`Year_Race`) and **Temporal validation** (`2022–2024 -> 2025`) are used for realistic generalization measurement.

| # | Notebook | Model | Validation Strategy | ROC-AUC | Accuracy | F1-Score |
|---|---|---|---|---:|---:|---:|
| 01 | `notebooks/submission_01.ipynb` | `CatBoostClassifier` baseline | Stratified random 80/20 | `0.94694` | `0.89769` | `0.73657` |
| 02 | `notebooks/submission_02.ipynb` | `LogisticRegression` | Stratified random 80/20 | `0.85541` | `0.77365` | `0.58354` |
| 03 | `notebooks/submission_03.ipynb` | `RandomForestClassifier` | Stratified random 80/20 | `0.93646` | `0.86165` | `0.71645` |
| 04 | `notebooks/submission_04.ipynb` | `XGBClassifier` (CPU) | Stratified random 80/20 | `0.94777` | `0.87105` | `0.73622` |
| 05 | `notebooks/submission_05.ipynb` | `LGBMClassifier` (CPU) | Stratified random 80/20 | `0.94791` | `0.86977` | `0.73540` |
| 06 | `notebooks/submission_06.ipynb` | `CatBoostClassifier (Optimized)` | Stratified random 80/20 | `0.94934` | `0.89974` | `0.74288` |
| 07 | `notebooks/submission_07.ipynb` | `XGBClassifier` (GPU + FE) | Stratified random 80/20 | `0.94952` | `0.86790` | `0.73397` |
| 08 | `notebooks/submission_08.ipynb` | `XGBClassifier` (GPU + Race/Temporal) | Race `GroupShuffleSplit` 80/20 | `0.93423` | `0.86947` | `0.72202` |
| 09 | `notebooks/submission_09.ipynb` | Logit-Blend Ensemble (XGB GPU + LGBM + CB) | 5-Fold Race `GroupKFold` OOF | `0.93272` | `0.88279` | `0.69923` |
| **10** | `notebooks/submission_10_final.ipynb` | **Final Optimized Logit-Blend Ensemble** | **5-Fold Race `GroupKFold` OOF** | **`0.93396`** | `0.88364` | `0.70261` |
| 10 (Temp) | `notebooks/submission_10_final.ipynb` | Final Optimized Logit-Blend Ensemble | Temporal (`2022–2024 -> 2025`) | `0.90525` | `0.84020` | `0.70852` |
| 10 (Ref) | `notebooks/submission_10_final.ipynb` | Final Optimized Logit-Blend Ensemble | Stratified random 80/20 | `0.95006` | `0.89963` | `0.74457` |

---

## Final Model Selection & Results

- **Selected Final Model:** `Final Optimized Logit-Blend Ensemble (XGB_GPU_d9_lr025_mcw25 [0.68] + LGBM_Tuned [0.32])`
  - **XGBoost GPU (`0.68` weight):** `n_estimators=703`, `max_depth=9`, `max_bin=128`, `learning_rate=0.025`, `subsample=0.8`, `colsample_bytree=0.65`, `min_child_weight=25`, `reg_alpha=1.5`, `reg_lambda=12.0`, `tree_method="hist"`, `device="cuda"`.
  - **LightGBM (`0.32` weight):** `n_estimators=614`, `learning_rate=0.03`, `num_leaves=63`, `min_child_samples=50`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.75`, `reg_alpha=0.5`, `reg_lambda=5.0`, `device="cpu"`, `n_jobs=-1`.
- **Improvement:** Outperforms both Submission 09's ensemble (`0.93272` → `0.93396` on 5-Fold Race OOF) and the best individual Submission 10 model (`XGB_GPU_d9_lr025_mcw25` at `0.93393` Race OOF, `LGBM_Tuned` at `0.93361` Race OOF / `0.90551` Temporal 2025), while improving Stratified Random 80/20 reference ROC-AUC from `0.94952` (Sub 07) to `0.95006`.
- **Full-Data Final Fit & Inference Timing:** Training time `25.52s`, test inference time `4.22s`.
- **Top Feature Drivers (Blended Gain Importance):** `Is_2023`, `Compound_Stint_MEDIUM_1`, `Stint`, `TyreLife_frac_Lap`, `TyreLife_per_Stint`, `Compound_Stint_INTERMEDIATE_4`, `TyreLife`, `Abs_LapTime_Delta`.

---

## Feature Engineering & Leakage Audit Summary

Submission 10 uses **25 verified single-row features** (`20` numerical, `5` categorical) with strict per-fold preprocessing (`SimpleImputer` + `OneHotEncoder` fit only inside training folds):

- **Numerical (20):** `Year`, `PitStop`, `LapNumber`, `Stint`, `TyreLife`, `Position`, `LapTime (s)`, `LapTime_Delta`, `Cumulative_Degradation`, `Position_Change`, `TyreLife_sq`, `TyreLife_log1p`, `TyreLife_per_Stint`, `TyreLife_frac_Lap`, `Deg_per_TyreLap`, `Abs_Position_Change`, `Abs_LapTime_Delta`, `LapTime_Delta_Ratio`, `Deg_x_TyreLife`, `Is_2023`.
- **Categorical (5):** `Driver`, `Compound`, `Race`, `Compound_Stint`, `Race_Compound`.
- **Leakage Controls Applied:**
  - Excluded `RaceProgress` because implied total race laps (`LapNumber / RaceProgress`) varies within-race across ~82.5 unique values/race.
  - Excluded cross-row rolling/lag driver features because `35,674` of `37,038` `(Year, Race, Driver)` keys overlap between train and test.

---

## GPU Configuration

- **Hardware:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`6144 MiB` VRAM, Driver `621.24`).
- **XGBoost (`3.4.1`):** Runs directly on CUDA GPU (`tree_method="hist"`, `device="cuda"`), verified via smoke test and VRAM monitoring (`207 MiB / 6144 MiB` peak VRAM).
- **LightGBM (`4.7.0`):** Explicitly tested for GPU/CUDA support; the standard PyPI Windows wheel was compiled without `-DUSE_CUDA=1` or `-DUSE_GPU=1`, so LightGBM runs multithreaded on CPU (`n_jobs=-1`) cleanly without silent XGBoost fallback.

---

## Project Structure

```text
F1-Pit-Stop-Prediction/
├── data/                  # train.csv, test.csv, sample_submission.csv (added manually, not committed)
├── notebooks/             # submission_01.ipynb .. submission_09.ipynb, submission_10_final.ipynb
├── submissions/           # submission_01.csv .. submission_09.csv, final_submission.csv
├── models/                # saved models (.cbm, .joblib, .json), submission_09/, final_model/
│   └── final_model/       # xgboost_gpu_final.json, lightgbm_final.joblib, ohe_preprocessor.joblib, final_model_config.json
├── results/               # submission_XX_results.json, comparison CSVs, feature importance CSV, evaluation plots (.png)
├── src/                   # helper scripts
├── requirements.txt
└── README.md
```

---

## Setup & Running the Final Notebook

```bash
python -m venv venv
# Windows: venv\Scripts\activate     macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `data/`.
2. Activate the virtual environment (`venv`) and open `notebooks/submission_10_final.ipynb` in Jupyter / VS Code, then choose **Run All**.
   - GPU verification runs upfront (fails loudly if CUDA XGBoost is unavailable rather than falling back to CPU).
   - Outputs are written to `submissions/final_submission.csv`, `models/final_model/`, and `results/`.

---

## Final Submission File

- **Path:** `submissions/final_submission.csv`
- **Format:** `id,PitNextLap` (`188,165` prediction rows matching `data/sample_submission.csv` IDs and ordering exactly).
- **Verified Checks:** Exact header `['id', 'PitNextLap']`, no missing/NaN values, no infinite values, no duplicate IDs, all probabilities in `[0, 1]` (`min = 0.00038`, `max = 0.98179`, `mean = 0.19815`).
