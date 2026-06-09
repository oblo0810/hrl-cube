import os
import random
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from hrl_cube.data.dataset import CubeCurriculumDataset
from hrl_cube.models.model import ResNetModel

# Hyperparameters
BATCHES_PER_EPOCH = 500
BATCH_SIZE = 2048

MAX_MASK_SIZE = 8
MAX_SCRAMBLE_LENGTH = 11
ENDGAME_EPOCHS = 20  # How many epochs to train on the fully mixed, generalized data


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models"):
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


import torch
from tqdm import tqdm


def run_training_epoch(
    model, train_dataloader, test_dataloaders, optimizer, loss_fn, device, phase_name
):
    """A helper function to run one full pass of training and evaluation."""

    # ==========================
    #      TRAINING PHASE
    # ==========================
    model.train()
    train_loss = 0.0

    # Wrap ONLY the training dataloader with tqdm
    progress_bar = tqdm(train_dataloader, desc=f"🏋️ Training {phase_name}", leave=False)

    for batch_idx, batch in enumerate(progress_bar):
        data_batch, label_batch = batch
        data_batch = data_batch.to(device, dtype=torch.float32)
        label_batch = label_batch.to(device, dtype=torch.float32).view(-1, 1)

        optimizer.zero_grad()
        output = model(data_batch)
        loss = loss_fn(output, label_batch)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

        # Calculate running average loss and update the progress bar text
        running_loss = train_loss / (batch_idx + 1)
        progress_bar.set_postfix({"loss": f"{running_loss:.4f}"})

    avg_train_loss = train_loss / train_dataloader.dataset.batches_per_epoch

    # ==========================
    #     EVALUATION PHASE
    # ==========================
    model.eval()
    print(f"\n{phase_name}")
    print(f"  -> Train Loss: {avg_train_loss:.4f}")
    print("  -> Evaluation Results:")

    with torch.no_grad():
        # Standard loop for evaluation (No tqdm)
        for sl in range(1, 9):
            val_loss = 0.0
            correct_predictions = 0
            total_predictions = 0

            loader = test_dataloaders[sl]
            for batch in loader:
                data_batch, label_batch = batch
                data_batch = data_batch.to(device, dtype=torch.float32)
                label_batch = label_batch.to(device, dtype=torch.float32).view(-1, 1)

                output = model(data_batch)
                loss = loss_fn(output, label_batch)
                val_loss += loss.item()

                rounded_preds = torch.round(output)
                correct_predictions += (rounded_preds == label_batch).sum().item()
                total_predictions += label_batch.size(0)

            avg_val_loss = val_loss / loader.dataset.batches_per_epoch
            accuracy = (correct_predictions / total_predictions) * 100

            # Back to standard print since the progress bar is gone
            print(
                f"     [Scramble Length {sl}] Loss: {avg_val_loss:.4f} | Accuracy: {accuracy:.2f}%"
            )

    print("-" * 50)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = ResNetModel(
        state_dim=48,
        one_hot_depth=6,
        h1_dim=1024,
        resnet_dim=256,
        num_resnet_blocks=2,
        out_dim=1,
        batch_norm=True,
    ).to(device)

    train_dataset = CubeCurriculumDataset(
        batches_per_epoch=BATCHES_PER_EPOCH, batch_size=BATCH_SIZE
    )

    g = torch.Generator()
    g.manual_seed(42)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=None,
        num_workers=4,
        prefetch_factor=2,
        worker_init_fn=seed_worker,
        generator=g,
    )

    test_dataloaders = {}
    for sl in range(1, 9):
        # We test with MAX_MASK_SIZE because if it can solve a scramble with all pieces,
        # the smaller masks are mathematically easier subsets.
        test_dataset = CubeCurriculumDataset(
            batches_per_epoch=5,
            batch_size=1000,
            start_scramble=sl,
            start_mask=MAX_MASK_SIZE,
        )
        test_dataloaders[sl] = DataLoader(test_dataset, batch_size=None)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    try:
        # ==========================================
        #  PHASE 1: CURRICULUM WARM-UP
        # ==========================================
        print("\n🚀 STARTING PHASE 1: CURRICULUM WARM-UP")
        for current_mask in range(1, MAX_MASK_SIZE + 1):
            for current_scramble in range(1, MAX_SCRAMBLE_LENGTH + 1):
                # Set specific upper limits
                train_dataset.scramble_length = current_scramble
                train_dataset.mask_size = current_mask

                phase_title = f"[WARM-UP] Mask: {current_mask}/{MAX_MASK_SIZE} | Scramble: {current_scramble}/{MAX_SCRAMBLE_LENGTH}"
                run_training_epoch(
                    model,
                    train_dataloader,
                    test_dataloaders,
                    optimizer,
                    loss_fn,
                    device,
                    phase_title,
                )

        # ==========================================
        #  PHASE 2: ENDGAME GENERALIZATION
        # ==========================================
        print("\n🔥 STARTING PHASE 2: ENDGAME MASTERY 🔥")
        # Lock dataset at absolute maximums.
        # Because of distribute_sl/ms logic, batches will now be a total mix of EVERYTHING.
        train_dataset.scramble_length = MAX_SCRAMBLE_LENGTH
        train_dataset.mask_size = MAX_MASK_SIZE

        for epoch in range(1, ENDGAME_EPOCHS + 1):
            phase_title = (
                f"[ENDGAME MASTERY] Epoch: {epoch}/{ENDGAME_EPOCHS} (Fully Mixed Data)"
            )
            run_training_epoch(
                model,
                train_dataloader,
                test_dataloaders,
                optimizer,
                loss_fn,
                device,
                phase_title,
            )

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current model state...")

    save_final_model(model)


if __name__ == "__main__":
    train()
