import os
import torch
from hrl_cube.models.model import ResNetModel

from datetime import datetime
import json
from hrl_cube.models.model import ModelConfig
from hrl_cube.models.model_manager import ManagerAgent, ManagerModel, ManagerModelConfig
from hrl_cube.environments import Environment, make_env
from hrl_cube.heuristics.pattern_db import PDB, PdbHeuristic


def load_model(model_path: str, device: torch.device) -> ResNetModel:
    """Load a saved worker model from disk, reading model_config.json if available."""
    config_path = os.path.join(os.path.dirname(model_path), "model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        filtered_dict = {k: v for k, v in config_dict.items() if hasattr(ModelConfig, k)}
        config = ModelConfig(**filtered_dict)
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

    for state_dim in [48, 24, 16]:
        try:
            model = ResNetModel(
                state_dim=state_dim,
                one_hot_depth=6 if state_dim != 16 else 16,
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


def load_pdb_heuristic(store_path: str, env: Environment) -> PdbHeuristic:
    """Load a precomputed PDB store as a worker heuristic.

    A store directory -- ``precomputed_pdbs/cube2``, written by
    ``scripts/heuristics/fingerprint.py`` -- holds one fingerprint table per
    subgoal (the full-mask table included), so the heuristic is exact on
    every subgoal: no fallback bounds, and a greedy rollout or descent
    never has to backtrack. That is the same worker the evaluation harness
    calls ``pdb``, which is what makes a manager trained against it
    comparable to the numbers that harness reports.

    Raises:
        ValueError: if the store leaves any subgoal to the sub-subset
            bound. A manager trained against a bounding worker gets
            sub-optimal move costs and worker failures it would never see
            with the exact one, so an inexact database is refused rather
            than warned about.
    """
    pdb = PDB.load_store(store_path, env)
    heuristic = PdbHeuristic(env, pdb=pdb)
    print(
        f"Loaded PDB worker from {store_path}: "
        f"{len(pdb.fingerprint_tables)} tables, "
        f"{sum(len(t) for t in pdb.fingerprint_tables.values()):,} entries, "
        f"exact={heuristic.is_exact}"
    )
    if not heuristic.is_exact:
        raise ValueError(
            f"{store_path} leaves {len(heuristic.submask_indeces)} subgoals to "
            "the sub-subset bound, so the worker would not be exact. The "
            "complete store -- the one the evaluation harness uses, with the "
            "full-mask table attached -- answers every subgoal exactly; "
            "rebuild it with scripts/heuristics/fingerprint.py including the "
            "full mask size."
        )
    return heuristic


def load_manager_model(model_path: str, device: torch.device) -> ManagerModel:
    """Load a saved manager model from disk, reading manager_model_config.json if available."""
    config_path = os.path.join(os.path.dirname(model_path), "manager_model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        filtered_dict = {k: v for k, v in config_dict.items() if hasattr(ManagerModelConfig, k)}
        config = ManagerModelConfig(**filtered_dict)
    else:
        config = ManagerModelConfig()

    model = ManagerModel(
        state_dim=config.state_dim,
        one_hot_depth=config.one_hot_depth,
        mask_dim=config.mask_dim,
        hidden_dim=config.hidden_dim,
        num_resnet_blocks=config.num_resnet_blocks,
        blind=config.blind,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def blind_ordering(
    model: ManagerModel, mask_dim: int, device: torch.device
) -> list[int]:
    """The one piece ordering a blind manager follows on every puzzle.

    A blind manager ignores the state, so its greedy choice depends only on the
    mask of pieces already placed. The whole schedule can therefore be read off
    up front, without scrambling anything or running a single worker search.

    It walks through ``ManagerAgent.select_subgoal``, the same call ``Solver``
    makes, so the returned ordering is what the solver will actually do.
    """
    if not model.blind:
        raise ValueError(
            "a sighted manager's ordering depends on the puzzle it is looking at; "
            "roll it out with Solver.solve instead of reading it off here"
        )

    agent = ManagerAgent(model=model)
    mask = torch.zeros(1, mask_dim, device=device)
    state = torch.zeros(1, model.state_dim, device=device)

    ordering = []
    for _ in range(mask_dim):
        next_mask = agent.select_subgoal(state, mask)
        ordering.append(int((next_mask - mask).argmax()))
        mask = next_mask
    return ordering


def load_env_from_config(model_path: str, batch_size: int, device: torch.device) -> Environment:
    """Read env_name from model_config.json or manager_model_config.json (defaulting to Cube2x2Batch) and instantiate the environment."""
    model_dir = os.path.dirname(model_path)
    for cfg_name in ["model_config.json", "manager_model_config.json", "run_config.json"]:
        cfg_path = os.path.join(model_dir, cfg_name)
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r") as f:
                    data = json.load(f)
                if "env_name" in data and data["env_name"]:
                    return make_env(data["env_name"], batch_size=batch_size, device=device)
            except Exception:
                pass
    return make_env("Cube2x2Batch", batch_size=batch_size, device=device)


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models") -> str:
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")
    return save_dir

