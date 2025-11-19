"""train_transformer.py
Quick training loop for the SimpleTransformer model (small demo).
"""
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import numpy as np
from data_prep import load_data, create_windows, scale_train_val_test
from models import SimpleTransformer
import joblib

def train():
    df = load_data('/mnt/data/time_series_dataset.csv')
    X, y, cols = create_windows(df, input_width=30, forecast_horizon=1, target_col='demand')
    X_train, y_train, X_val, y_val, X_test, y_test = scale_train_val_test(X, y)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    model = SimpleTransformer(input_size=X_train.shape[2], d_model=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    best_val = float('inf')
    for epoch in range(1, 11):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        # validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_losses.append(criterion(out, yb).item())
        avg_train = np.mean(train_losses)
        avg_val = np.mean(val_losses)
        print(f"Epoch {epoch}: train MSE={avg_train:.4f}, val MSE={avg_val:.4f}")
        if avg_val < best_val:
            best_val = avg_val
            torch.save(model.state_dict(), 'best_transformer.pth')
    print('Transformer training complete. Artifact: best_transformer.pth')

if __name__ == '__main__':
    train()