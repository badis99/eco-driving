import os
import json
from typing import Tuple

import pandas as pd
import numpy as np
import joblib

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 128)):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def prepare_numeric(df: pd.DataFrame, target_col: str = 'eco_score') -> Tuple[pd.DataFrame, pd.Series]:
    num = df.select_dtypes(include=[np.number]).copy()
    if target_col not in num.columns:
        raise ValueError(f"'{target_col}' not found in numeric columns")
    X = num.drop(columns=[target_col])
    y = num[target_col]
    # drop constant columns
    nunique = X.nunique(dropna=True)
    const = nunique[nunique <= 1].index.tolist()
    if const:
        X = X.drop(columns=const)
    return X, y


def train(csv_path: str = 'combined_eco_scores.csv', out_dir: str = 'models',
          test_size: float = 0.2, epochs: int = 12, batch_size: int = 4096, lr: float = 1e-3):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, skipinitialspace=True)
    X, y = prepare_numeric(df, target_col='eco_score')

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    imputer = SimpleImputer(strategy='median')
    scaler = StandardScaler()

    X_train_imp = imputer.fit_transform(X_train.values)
    X_train_proc = scaler.fit_transform(X_train_imp)

    X_test_imp = imputer.transform(X_test.values)
    X_test_proc = scaler.transform(X_test_imp)

    # tensors
    Xtr = torch.from_numpy(X_train_proc.astype('float32'))
    ytr = torch.from_numpy(y_train.to_numpy().astype('float32'))
    Xte = torch.from_numpy(X_test_proc.astype('float32'))
    yte = torch.from_numpy(y_test.to_numpy().astype('float32'))

    train_ds = TensorDataset(Xtr, ytr)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = MLP(in_dim=Xtr.shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        net.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = net(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        avg = total_loss / len(train_ds)
        print(f'Epoch {ep+1}/{epochs} - train MSE: {avg:.6f}')

    # eval on test
    net.eval()
    with torch.no_grad():
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        Xte_device = Xte.to(device)
        preds = net(Xte_device).cpu().numpy()

    mse = float(mean_squared_error(y_test.to_numpy(), preds))
    r2 = float(r2_score(y_test.to_numpy(), preds))

    # save model and preprocessing
    os.makedirs(out_dir, exist_ok=True)
    pt_path = os.path.join(out_dir, 'eco_model.pt')
    torch.save(net.state_dict(), pt_path)

    prep = {'imputer': imputer, 'scaler': scaler, 'features': X.columns.tolist()}
    prep_path = os.path.join(out_dir, 'preprocessing.joblib')
    joblib.dump(prep, prep_path)

    result = {
        'pt_path': pt_path,
        'prep_path': prep_path,
        'mse': mse,
        'r2': r2,
        'n_train': int(Xtr.shape[0]),
        'n_test': int(Xte.shape[0])
    }

    print('Training complete:')
    print(result)
    return result


if __name__ == '__main__':
    train()
