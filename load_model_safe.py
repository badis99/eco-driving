from embed_preprocessing import PreprocessingModel
import torch, torch.nn as nn
# allowlist the custom class for safe loading
torch.serialization.add_safe_globals([PreprocessingModel])
model = torch.load('models/eco_model.pt', map_location='cpu', weights_only=False)
print('Loaded type:', type(model))
print('is nn.Module:', isinstance(model, nn.Module))
if isinstance(model, nn.Module):
    print('has features attr:', hasattr(model, 'features'))
    if hasattr(model, 'features'):
        print('n_features:', len(getattr(model, 'features')))
        print('sample features:', getattr(model, 'features')[:10])
    print('buffers:', list(model._buffers.keys()))
