import os
from datetime import datetime
import torch
from torch.utils.data import DataLoader

from hrl_cube.models.model import ResNetModel
from hrl_cube.data.dataset import CubeCurriculumDataset

N_EPOCHS = 1
BATCHES_PER_EPOCH = 128
BATCH_SIZE = 10_000

MAX_MASK_SIZE = 8
MAX_SCRAMBLE_LENGTH = 11


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models"):
    """
    Saves the model's state dictionary to a folder named with the current date/time.
    """
    # Create a folder name with the current date and time (e.g., 2026-05-16_16-05-09)
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, "model_final.pt")

    # Save the model
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = ResNetModel(
        state_dim=48,
        one_hot_depth=6,
        h1_dim=5000,
        resnet_dim=1000,
        num_resnet_blocks=4,
        out_dim=1,
        batch_norm=True
    )

    # ==========================
    #      SETUP DATALOADERS
    # ==========================

    # 1. Training Set (Curriculum Learning)
    train_dataset = CubeCurriculumDataset(batches_per_epoch=BATCHES_PER_EPOCH, batch_size=BATCH_SIZE)
    train_dataloader = DataLoader(train_dataset, batch_size=None)

    # 2. Test Sets (Lengths 1 to 8)
    test_dataloaders = {}
    for sl in range(1, 9):
        test_dataset = CubeCurriculumDataset(
            batches_per_epoch=5,
            batch_size=1000,
            start_scramble=sl,
            start_mask=8
        )
        test_dataloaders[sl] = DataLoader(test_dataset, batch_size=None)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()

    n_epochs = N_EPOCHS
    model.to(device)
    try:
        for epoch in range(n_epochs):
            for _ in range(MAX_SCRAMBLE_LENGTH):
                for _ in range(MAX_MASK_SIZE):

                    current_scramble = train_dataset.scramble_length
                    current_mask = train_dataset.mask_size

                    # ==========================
                    #        TRAINING PHASE
                    # ==========================
                    model.train()
                    train_loss = 0.0

                    for batch_idx, batch in enumerate(train_dataloader):
                        data_batch, label_batch = batch

                        data_batch = data_batch.to(device, dtype=torch.float32)
                        label_batch = label_batch.to(device, dtype=torch.float32).view(-1, 1)

                        optimizer.zero_grad()
                        output = model(data_batch)
                        loss = loss_fn(output, label_batch)

                        loss.backward()
                        optimizer.step()

                        train_loss += loss.item()

                    avg_train_loss = train_loss / train_dataset.batches_per_epoch

                    # ==========================
                    #      EVALUATION PHASE
                    # ==========================
                    model.eval()

                    print(f"\nEpoch {epoch + 1}/{n_epochs} | Scramble: {current_scramble} | Mask: {current_mask}")
                    print(f"  -> Train Loss: {avg_train_loss:.4f}")
                    print("  -> Evaluation Results:")

                    with torch.no_grad():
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

                            print(f"     [Scramble Length {sl}] Loss: {avg_val_loss:.4f} | Accuracy: {accuracy:.2f}%")

                    print("-" * 50)

                    # Update curriculum difficulty for the next training pass
                    train_dataset.increase_difficulty(scramble_step=1, mask_step=0)

                # Reset scramble and increase mask size
                train_dataset.scramble_length = 1
                train_dataset.increase_difficulty(scramble_step=0, mask_step=1)
    except KeyboardInterrupt:
        save_final_model(model)
    finally:
        # ==========================
        #   SAVE AT THE VERY END
        # ==========================
        save_final_model(model)


if __name__ == "__main__":
    train()
