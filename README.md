# Advanced Time Series Forecasting (LSTM & Transformer) - Sample Project

This project contains:
- A synthetic multivariate time series dataset (`/mnt/data/time_series_dataset.csv`)
- Example code for preprocessing, training LSTM and Transformer models, and explainability using SHAP.

Folder: `/mnt/data/ts_project`

How to run:
1. Create a virtualenv and install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
2. Inspect dataset: `/mnt/data/time_series_dataset.csv`
3. Run training (quick demo):
   ```bash
   python train_lstm.py
   # or
   python train_transformer.py
   ```
4. Run explainability:
   ```bash
   python explain_shap.py
   ```

This is a demonstration scaffold — adapt hyperparameters and dataset for production use.