from rapidcube import rapidcube
from torch import torch

from hrl_cube.models.model import ResNetModel


def test_model():
    deepcubea_model = ResNetModel(
        state_dim=48,  # 54 facelets on a standard 3x3x3 Rubik's Cube
        one_hot_depth=6,  # 6 possible colors for each facelet
        h1_dim=5000,  # The massive first dense layer used to capture initial combinatorial patterns
        resnet_dim=1000,  # The network compresses the 5000 neurons down to 1000 for the residual blocks
        num_resnet_blocks=4,  # DeepCubeA specifically used 4 residual blocks for the Rubik's Cube
        out_dim=1,  # Outputs a single continuous value: the estimated "cost-to-go" (distance to solved state)
        batch_norm=True  # Batch normalization is used to stabilize the massive 5000-neuron expansion layer
    )

    deepcubea_model.eval()

    c = rapidcube.Cube2x2()

    t = torch.tensor([c.to_sticker_array() for _ in range(2)]).unsqueeze(0)
    print(t.shape)

    with torch.no_grad():
        print(deepcubea_model(t))


def find_idxes():
    ALL = [
        "self.get_corner_sticker_idx(0, 0)",
        "self.get_corner_sticker_idx(1, 0)",
        "self.get_corner_sticker_idx(3, 0)",
        "self.get_corner_sticker_idx(2, 0)",
        "self.get_corner_sticker_idx(2, 2)",
        "self.get_corner_sticker_idx(1, 1)",
        "self.get_corner_sticker_idx(6, 1)",
        "self.get_corner_sticker_idx(5, 2)",
        "self.get_corner_sticker_idx(3, 2)",
        "self.get_corner_sticker_idx(2, 1)",
        "self.get_corner_sticker_idx(7, 1)",
        "self.get_corner_sticker_idx(6, 2)",
        "self.get_corner_sticker_idx(7, 0)",
        "self.get_corner_sticker_idx(6, 0)",
        "self.get_corner_sticker_idx(4, 0)",
        "self.get_corner_sticker_idx(5, 0)",
        "self.get_corner_sticker_idx(0, 2)",
        "self.get_corner_sticker_idx(3, 1)",
        "self.get_corner_sticker_idx(4, 1)",
        "self.get_corner_sticker_idx(7, 2)",
        "self.get_corner_sticker_idx(1, 2)",
        "self.get_corner_sticker_idx(0, 1)",
        "self.get_corner_sticker_idx(5, 1)",
        "self.get_corner_sticker_idx(4, 2)",
    ]

    result = {}

    for i in range(0, 8):
        occs = []
        for j, w in enumerate(ALL):
            if f"{i}," in w:
                print(w)
                occs.append(j)

        result[i] = occs

    print(result)
    return result


if __name__ == "__main__":
    find_idxes()
