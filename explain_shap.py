"""explain_shap.py
Demonstration of SHAP feature importance for LSTM predictions using a simple sampling approach.
Note: SHAP with deep models can be slow; this is a minimal demo.
"""
import numpy as np
import joblib
import torch
from models import LSTMForecaster
from data_prep import load_data, create_windows, scale_train_val_test
import shap

def explain():
    df = load_data('/mnt/data/time_series_dataset.csv')
    X, y, cols = create_windows(df, input_width=30, forecast_horizon=1, target_col='demand')
    X_train, y_train, X_val, y_val, X_test, y_test = scale_train_val_test(X, y)
    # load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LSTMForecaster(input_size=X_train.shape[2], hidden_size=64)
    model.load_state_dict(torch.load('best_lstm.pth', map_location='cpu'))
    model.eval()
    # Use a wrapper for SHAP that calls model on numpy arrays
    def f(x):
        # x shape: (n, seq_len, features)
        x_t = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            out = model(x_t).numpy()
        return out
    # sample background and test
    background = X_train[np.random.choice(len(X_train), size=100, replace=False)]
    test_samples = X_test[:50]
    explainer = shap.KernelExplainer(lambda z: f(z), background.reshape(background.shape[0], -1))
    # KernelExplainer expects 2D input; we will flatten windows, and wrap f appropriately
    def f_flat(z_flat):
        z = z_flat.reshape(-1, X_train.shape[1], X_train.shape[2])
        return f(z)
    explainer = shap.KernelExplainer(f_flat, background.reshape(background.shape[0], -1))
    shap_values = explainer.shap_values(test_samples.reshape(test_samples.shape[0], -1), nsamples=200)
    # aggregate per-feature by averaging absolute shap across timesteps
    shap_arr = np.abs(shap_values).reshape(test_samples.shape[0], X_train.shape[1], X_train.shape[2])
    mean_imp = shap_arr.mean(axis=(0,1))
    for name, imp in zip(cols, mean_imp):
        print(f"Feature: {name} Importance: {imp:.4f}")
if __name__ == '__main__':
    explain()