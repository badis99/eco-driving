import torch

m = torch.load('models/eco_model.pt', map_location='cpu')
print('Loaded type:', type(m))
try:
    import torch.nn as nn
    print('is nn.Module:', isinstance(m, nn.Module))
    if isinstance(m, nn.Module):
        print('has features attr:', hasattr(m, 'features'))
        if hasattr(m, 'features'):
            print('n_features:', len(getattr(m, 'features')))
            print('sample features:', getattr(m, 'features')[:10])
        print('buffers:', list(m._buffers.keys()))
except Exception as e:
    print('inspect error', e)
if isinstance(m, dict):
    print('state_dict keys sample:', list(m.keys())[:20])
