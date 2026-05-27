# Cube Model Testing Scripts

Lightweight test utilities to evaluate 2x2 cube models without full search algorithms.

## Usage

### Test 1: Scramble and Evaluate

```bash
uv run python src/hrl_cube/scripts/tests/test_scramble.py \
  --model <path_to_model> \
  --scramble <num_moves>
```

**Example:**
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble.py \
  --model saved_models/2026-05-27_17-30-48/model_final.pt \
  --scramble 5
```

### Test 2: Scramble + Mask and Evaluate

Supports three mask modes:

#### Mode A: All stickers visible
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble_and_mask.py \
  --model <path_to_model> \
  --scramble <num_moves>
```

#### Mode B: Random mask with k visible corner positions
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble_and_mask.py \
  --model <path_to_model> \
  --scramble <num_moves> \
  --mask-k <number_of_corners>
```

**Example (k=2 → 6 visible stickers):**
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble_and_mask.py \
  --model saved_models/2026-05-27_17-30-48/model_final.pt \
  --scramble 4 \
  --mask-k 2
```

#### Mode C: Exact mask specification
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble_and_mask.py \
  --model <path_to_model> \
  --scramble <num_moves> \
  --mask "1,1,0,0,1,1,0,0,..."
```

Mask format: comma-separated 24 values where 1=visible, 0=masked.

**Example:**
```bash
uv run python src/hrl_cube/scripts/tests/test_scramble_and_mask.py \
  --model saved_models/2026-05-27_17-30-48/model_final.pt \
  --scramble 4 \
  --mask "1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0"
```

## Output

Both scripts print:
- Device (CPU/CUDA)
- Model state_dim
- Scramble sequence (if any)
- Cube state and mask
- Current state value from model
- Predicted cost for each of 12 possible moves
- Best (lowest cost) action

## Shared Utilities

Module: `src/hrl_cube/scripts/tests/utils.py` (exposed via `__init__.py`)

- `load_model()`: Auto-detects state_dim (48 or 24)
- `get_scramble_sequence()`: Extract human-readable moves
- `print_model_costs()`: Print all action costs
- `print_cube_state()`: Print state and mask info

## Old Scripts

The original test scripts remain but are superseded by the organized versions here:
- Old: `src/hrl_cube/scripts/test_model_output.py`
- Old: `src/hrl_cube/scripts/test_masked_model_output.py`

