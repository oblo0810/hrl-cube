import torch
from hrl_cube.models.model import ResNetModel


def load_model(model_path: str, device: torch.device) -> ResNetModel:
    """Load a saved model from disk, auto-detecting state_dim."""
    for state_dim in [48, 24]:
        try:
            model = ResNetModel(
                state_dim=state_dim,
                one_hot_depth=6,
                h1_dim=1024,
                resnet_dim=256,
                num_resnet_blocks=2,
                out_dim=1,
                batch_norm=True,
            ).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            print(f"Loaded model with state_dim={state_dim}\n")
            return model
        except RuntimeError:
            continue

    raise RuntimeError(f"Could not load model from {model_path}")
