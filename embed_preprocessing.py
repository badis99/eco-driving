import os
import joblib
import torch
import torch.nn as nn
from train_torch import MLP


class PreprocessingModel(nn.Module):
    def __init__(self, mlp: MLP, features, median, mean, scale):
        super().__init__()
        self.mlp = mlp
        # store feature names as attribute (not a buffer)
        self.features = list(features)
        # register numeric arrays as buffers so they're saved with the module
        self.register_buffer('median', torch.tensor(median, dtype=torch.float32))
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('scale', torch.tensor(scale, dtype=torch.float32))

    def preprocess_numpy(self, X_raw):
        # X_raw: numpy array shape (n_samples, n_features) in same order as self.features
        import numpy as np
        X = X_raw.astype('float32')
        # impute medians
        med = self.median.cpu().numpy()
        mask = np.isnan(X)
        if mask.any():
            # broadcast medians
            X[mask] = np.take(med, np.where(mask)[1])
        # standardize
        X = (X - self.mean.cpu().numpy()) / (self.scale.cpu().numpy())
        return X

    def forward(self, x):
        # forward expects a torch tensor already preprocessed
        return self.mlp(x)

    def predict_from_numpy(self, X_raw):
        # convenience: take raw numpy array, preprocess and predict
        import torch
        Xp = self.preprocess_numpy(X_raw)
        xb = torch.from_numpy(Xp.astype('float32'))
        self.eval()
        with torch.no_grad():
            pred = self.mlp(xb.to(next(self.mlp.parameters()).device)).cpu().numpy()
        return pred


def build_embedded_model(prep_path='models/preprocessing.joblib', state_path='models/eco_model.pt', out_path='models/eco_model.pt'):
    if not os.path.exists(prep_path):
        raise FileNotFoundError(prep_path)
    if not os.path.exists(state_path):
        raise FileNotFoundError(state_path)

    prep = joblib.load(prep_path)
    features = prep['features']
    imputer = prep['imputer']
    scaler = prep['scaler']

    median = imputer.statistics_
    mean = scaler.mean_
    scale = scaler.scale_

    # instantiate MLP and load state dict (state_path may be a state_dict)
    mlp = MLP(in_dim=len(features))
    state = torch.load(state_path, map_location='cpu')
    if isinstance(state, dict) and not any(k.startswith('__') for k in state.keys()):
        # treat as state_dict
        mlp.load_state_dict(state)
    else:
        # if it's a full module, try to extract state_dict
        try:
            sd = state.state_dict()
            mlp.load_state_dict(sd)
        except Exception:
            raise ValueError('Unable to load model state from: ' + state_path)

    # build wrapper
    wrapper = PreprocessingModel(mlp, features, median, mean, scale)

    # save full module object
    torch.save(wrapper, out_path)

    # remove the old preprocessing file
    try:
        os.remove(prep_path)
    except Exception:
        pass

    return out_path


if __name__ == '__main__':
    out = build_embedded_model()
    print('Embedded model written to:', out)
