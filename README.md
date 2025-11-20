# Eco-Driving OBD Model

This repository contains a pipeline for aggregating OBD-II driving data, computing an eco-friendly score, and training a PyTorch model to predict this score from raw sensor signals.

## Project Structure

- `main.py` — Aggregates all CSVs in `obdiidata/`, computes an `eco_score` for each row, and writes `combined_eco_scores.csv`.
- `train_torch.py` — Trains a PyTorch MLP model on `combined_eco_scores.csv` to predict `eco_score` from numeric features. Saves:
  - `models/eco_model.pt` — Trained PyTorch model weights
  - `models/preprocessing.joblib` — Preprocessing pipeline (imputer, scaler, feature list)
- `predict.py` — Loads the model and preprocessing, generates predictions for new CSVs, and writes output files with predicted scores.

## Model Details

- **Type:** PyTorch MLP (Multi-Layer Perceptron)
- **Input:** Numeric OBD-II features (see `models/preprocessing.joblib` for feature list)
- **Output:** `eco_score_pred` (predicted eco-friendly score)
- **Training:**
  - Data: Aggregated from all CSVs in `obdiidata/`
  - Target: Heuristic `eco_score` computed from RPM, throttle, engine load, fuel trim, etc.
  - Preprocessing: Median imputation, standard scaling
  - Split: 80% train / 20% test
  - Final metrics (20 epochs, batch=2048):
    - Test MSE ≈ 0.96
    - Test R² ≈ 0.97

## Usage

### 1. Aggregate Data
```powershell
& .venv\Scripts\python.exe main.py
```
Creates `combined_eco_scores.csv` in the repo root.

### 2. Train Model
```powershell
& .venv\Scripts\python.exe train_torch.py
```
Saves model and preprocessing in `models/`.

### 3. Predict on New Data
```powershell
& .venv\Scripts\python.exe predict.py obdiidata\drive1.csv
# Or for all CSVs in a folder:
& .venv\Scripts\python.exe predict.py obdiidata --out-dir preds
```
Outputs files with `_pred.csv` suffix containing `eco_score_pred` column.

## File Descriptions
- `models/eco_model.pt` — PyTorch model weights
- `models/preprocessing.joblib` — Preprocessing pipeline (imputer, scaler, feature list)
- `combined_eco_scores.csv` — Aggregated dataset with computed eco scores

## Requirements
- Python 3.8+
- Packages: pandas, numpy, scikit-learn, torch, joblib
- (Recommended) Use a virtual environment: `.venv`

## Example Prediction Output
| ...features... | eco_score_pred |
|----------------|---------------|
| (various)      | 1016.64       |
| (various)      | 894.73        |
| (various)      | 1162.76       |

## Notes
- The model expects input CSVs to have the same columns as in training. Missing columns are filled with NaN and imputed.
- For best results, use real OBD-II data with similar feature distributions.
- You can retrain the model with different hyperparameters by editing `train_torch.py`.

## Contact
For questions or improvements, open an issue or contact the repository owner.
