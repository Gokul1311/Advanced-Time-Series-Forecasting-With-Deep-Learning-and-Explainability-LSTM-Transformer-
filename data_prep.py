"""data_prep.py
Utilities for loading the CSV, creating supervised windows, scaling, and train/test splits.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(path):
    df = pd.read_csv(path, parse_dates=False)
    return df

def create_windows(df, input_width=30, forecast_horizon=1, target_col='demand'):
    # returns X shape (n_windows, input_width, n_features) and y shape (n_windows,)
    cols = [c for c in df.columns if c not in ('time',)]
    data = df[cols].values
    X, y = [], []
    for i in range(len(data) - input_width - forecast_horizon + 1):
        X.append(data[i:i+input_width])
        y.append(data[i+input_width+forecast_horizon-1][cols.index(target_col)])
    X = np.stack(X)
    y = np.array(y)
    return X, y, cols

def scale_train_val_test(X, y, train_ratio=0.7, val_ratio=0.15):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    # fit scaler on train flattened features
    ns, w, f = X_train.shape
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, f))
    # transform
    def transform(X):
        s = scaler.transform(X.reshape(-1, f)).reshape(X.shape)
        return s
    X_train_s, X_val_s, X_test_s = transform(X_train), transform(X_val), transform(X_test)
    joblib.dump(scaler, 'scaler.joblib')
    return X_train_s, y_train, X_val_s, y_val, X_test_s, y_test