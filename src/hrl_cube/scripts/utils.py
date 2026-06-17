import os
import torch
from hrl_cube.models.model import ResNetModel

from datetime import datetime


import json
from hrl_cube.models.model import ModelConfig
from hrl_cube.models.model_manager import ManagerModel, ManagerModelConfig

def load_model(model_path: str, device: torch.device) -> ResNetModel:
    """Load a saved worker model from disk, reading model_config.json if available."""
    config_path = os.path.join(os.path.dirname(model_path), "model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config = ModelConfig(**config_dict)
        model = ResNetModel(
            state_dim=config.state_dim,
            one_hot_depth=config.one_hot_depth,
            h1_dim=config.h1_dim,
            resnet_dim=config.resnet_dim,
            num_resnet_blocks=config.num_resnet_blocks,
            out_dim=config.out_dim,
            batch_norm=config.batch_norm,
        ).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model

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

def load_manager_model(model_path: str, device: torch.device) -> ManagerModel:
    """Load a saved manager model from disk, reading manager_model_config.json if available."""
    config_path = os.path.join(os.path.dirname(model_path), "manager_model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config = ManagerModelConfig(**config_dict)
    else:
        config = ManagerModelConfig()

    model = ManagerModel(
        state_dim=config.state_dim,
        one_hot_depth=config.one_hot_depth,
        mask_dim=config.mask_dim,
        hidden_dim=config.hidden_dim,
        num_resnet_blocks=config.num_resnet_blocks,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models") -> str:
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")
    return save_dir
