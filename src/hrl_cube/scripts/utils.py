import os
import torch
from hrl_cube.models.model import ResNetModel

from datetime import datetime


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


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models") -> str:
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")
    return save_dir
