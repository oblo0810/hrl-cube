import os
from datetime import datetime
import torch
from torch.utils.data import DataLoader

from hrl_cube.models.model import ResNetModel
from hrl_cube.data.dataset import CubeCurriculumDataset

# Tweaked Hyperparameters for better CPU/GPU balance
BATCHES_PER_EPOCH = 500  # More weight updates per curriculum step!
BATCH_SIZE = 2048  # Small enough for Python to generate quickly

MAX_MASK_SIZE = 8
MAX_SCRAMBLE_LENGTH = 11


def save_final_model(model: torch.nn.Module, base_dir: str = "saved_models"):
    # Create a folder name with the current date and time
    run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(base_dir, run_timestamp)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "model_final.pt")

    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Training Complete! Final model saved to: {save_path}")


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
        batch_norm=True
    )

    # 1. Training Set
    train_dataset = CubeCurriculumDataset(batches_per_epoch=BATCHES_PER_EPOCH, batch_size=BATCH_SIZE)
    # Hint: If it's still slow, try setting num_workers=2 or 4 here to generate data on multiple CPU cores
    train_dataloader = DataLoader(train_dataset, batch_size=None, num_workers=4, prefetch_factor=2)

    # 2. Test Sets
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
    model.to(device)

    try:
        # ==========================
        #    NEW CURRICULUM LOGIC
        # ==========================
        # Outer loop: Start with 1 piece visible, then 2, then 3...
        for current_mask in range(1, MAX_MASK_SIZE + 1):

            # Inner loop: Start with 1 move scrambles, then 2, then 3...
            for current_scramble in range(1, MAX_SCRAMBLE_LENGTH + 1):

                # Explicitly set the difficulty for this phase!
                train_dataset.scramble_length = current_scramble
                train_dataset.mask_size = current_mask

                # --- TRAINING PHASE ---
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

                # --- EVALUATION PHASE ---
                model.eval()

                print(
                    f"\nMask Size: {current_mask}/{MAX_MASK_SIZE} | Scramble: {current_scramble}/{MAX_SCRAMBLE_LENGTH}")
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

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current model state...")

    # Save model
    save_final_model(model)


if __name__ == "__main__":
    train()
