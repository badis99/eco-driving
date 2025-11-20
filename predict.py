import os
import argparse
import glob
from typing import List

import joblib
import pandas as pd
import numpy as np
import torch
import torch.nn as nn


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


def _gather_inputs(path: str) -> List[str]:
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, '*.csv')))
    # glob patterns or single file
    matches = sorted(glob.glob(path))
    if matches:
        return matches
    if os.path.isfile(path):
        return [path]
    raise FileNotFoundError(path)


def predict_file(csv_path: str, model: nn.Module, prep: dict, device: torch.device, out_dir: str = None, suffix: str = '_pred'):
    df = pd.read_csv(csv_path, skipinitialspace=True)
    features = prep.get('features', [])

    # ensure feature columns exist in df; if missing, add NaNs
    missing = [c for c in features if c not in df.columns]
    for c in missing:
        df[c] = np.nan

    X = df[features].values.astype('float32')

    # apply preprocessing
    X_imp = prep['imputer'].transform(X)
    X_proc = prep['scaler'].transform(X_imp)

    # to tensor and predict
    model.to(device)
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_proc).to(device)
        preds = model(xb).cpu().numpy()

    df['eco_score_pred'] = preds

    # determine output path
    base = os.path.basename(csv_path)
    name, ext = os.path.splitext(base)
    out_name = f"{name}{suffix}{ext}"
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, out_name)
    else:
        out_path = os.path.join(os.path.dirname(csv_path), out_name)

    df.to_csv(out_path, index=False)
    return out_path


def main():
    p = argparse.ArgumentParser(description='Generate eco_score predictions using a PyTorch .pt model and preprocessing.joblib')
    p.add_argument('input', help='Input CSV file, glob pattern, or directory containing CSVs')
    p.add_argument('--pt', default='models/eco_model.pt', help='Path to .pt model file')
    p.add_argument('--prep', default='models/preprocessing.joblib', help='Path to preprocessing joblib')
    p.add_argument('--out-dir', default=None, help='Directory to write prediction CSVs (defaults to each file dir)')
    p.add_argument('--device', default='cpu', choices=['cpu','cuda'], help='Device to run model on')
    p.add_argument('--suffix', default='_pred', help='Suffix to append to prediction filenames')
    args = p.parse_args()

    if not os.path.exists(args.pt):
        raise FileNotFoundError(args.pt)

    # Prefer a self-contained PyTorch module if available
    device = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')

    # If the checkpoint was saved as a full module that references a local
    # class (e.g. `PreprocessingModel`) allowlist it for safe loading.
    try:
        # If the saved checkpoint references a locally-defined class named
        # `PreprocessingModel` in `__main__`, make sure that name resolves
        # to the same class before unpickling.
        import embed_preprocessing
        import __main__ as main_mod
        setattr(main_mod, 'PreprocessingModel', embed_preprocessing.PreprocessingModel)
        torch.serialization.add_safe_globals([embed_preprocessing.PreprocessingModel])
    except Exception:
        # ignore if embed_preprocessing is not available
        pass

    loaded = torch.load(args.pt, map_location=device, weights_only=False)
    if isinstance(loaded, nn.Module):
        model = loaded
        # expect model.features to exist when embedded
        features = getattr(model, 'features', None)
        if features is None:
            raise ValueError('Loaded model does not expose feature list')
    else:
        # fallback: expect a preprocessing file and a state_dict
        if not os.path.exists(args.prep):
            raise FileNotFoundError(args.prep)
        prep = joblib.load(args.prep)
        features = prep.get('features')
        if not features:
            raise ValueError('No features found in preprocessing file')
        model = MLP(in_dim=len(features))
        model.load_state_dict(loaded)

    inputs = _gather_inputs(args.input)
    if not inputs:
        print('No input CSVs found for', args.input)
        return

    out_paths = []
    for f in inputs:
        print('Predicting:', f)
        # If model is self-contained it will preprocess internally
        if hasattr(model, 'predict_from_numpy'):
            import pandas as pd
            df = pd.read_csv(f, skipinitialspace=True)
            # ensure all expected cols exist
            missing = [c for c in model.features if c not in df.columns]
            for c in missing:
                df[c] = np.nan
            X_raw = df[model.features].values.astype('float32')
            preds = model.predict_from_numpy(X_raw)
            df['eco_score_pred'] = preds
            base = os.path.basename(f)
            name, ext = os.path.splitext(base)
            out_name = f"{name}{args.suffix}{ext}"
            if args.out_dir:
                os.makedirs(args.out_dir, exist_ok=True)
                out_path = os.path.join(args.out_dir, out_name)
            else:
                out_path = os.path.join(os.path.dirname(f), out_name)
            df.to_csv(out_path, index=False)
            print('Wrote:', out_path)
            out_paths.append(out_path)
        else:
            out = predict_file(f, model, prep, device, out_dir=args.out_dir, suffix=args.suffix)
            print('Wrote:', out)
            out_paths.append(out)

    print('Done. Generated', len(out_paths), 'prediction files.')


if __name__ == '__main__':
    main()
