from hrl_cube.models.model_manager import ManagerAgent, ManagerModel
from hrl_cube.models.model import WorkerAgent


def train_manager(manager_agent: ManagerAgent, worker_agent: WorkerAgent):
    pass


if __name__ == "__main__":
    model_manager = ManagerModel()
    manager_agent = ManagerAgent(model=model_manager)

    model = load_model(args.model, device)
    train_manager(manager_agent=manager_agent)
