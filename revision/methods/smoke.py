"""Check token pooling and a Compact-CNN forward pass on generated inputs."""

import numpy as np
import torch

from .histograms import histogram_pair
from .ssvep import WaytowichEEGNet, prepare_segments, trial_probabilities


def main():
    # The middle token spans samples [1, 3). Its midpoint falls in window two.
    flat, windows = histogram_pair([[1, 0, 1]], np.array([2, 1]), 4, 2, 2, 4)
    np.testing.assert_allclose(flat, [[1 / 3, 2 / 3]])
    np.testing.assert_allclose(windows, [[[0, 1], [0.5, 0.5]]])

    torch.manual_seed(42)
    torch.set_num_threads(2)
    trials = np.random.default_rng(42).standard_normal((2, 8, 1114)).astype(np.float32)
    segments = prepare_segments(trials)
    assert segments.shape == (2, 4, 8, 256)
    model = WaytowichEEGNet()
    probabilities = trial_probabilities(model, torch.from_numpy(segments.reshape(-1, 1, 8, 256)))
    assert probabilities.shape == (2, 12)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(2))
    print("Histogram counts and boundary assignment passed. Two SSVEP trials produced 12 probabilities each.")


if __name__ == "__main__":
    main()
