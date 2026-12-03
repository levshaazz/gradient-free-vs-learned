"""One fold and seed of the matched SSVEP Compact-CNN experiment.

PyTorch implementation of EEGNet_SSVEP (Waytowich et al., 2018), following
ARL EEGModels. See README.md for the model source and dataset citation.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from torch import nn
from torch.nn import functional as F

PROTOCOL = json.loads(Path(__file__).with_name("ssvep_protocol.json").read_text(encoding="utf-8"))
LABELS = np.arange(PROTOCOL["n_classes"])
SEGMENTS = PROTOCOL["segments_per_trial"]
TIME = PROTOCOL["sampling_hz"] * PROTOCOL["segment_seconds"]
CHANNELS = PROTOCOL["n_channels"]


def load_trials(data_dir):
    """Rebuild the retained class-major Nakanishi trials from s2.mat through s9.mat."""
    epochs, labels, groups = [], [], []
    for group in PROTOCOL["subjects"]:
        path = Path(data_dir) / f"s{group + 1}.mat"
        eeg = loadmat(path)["eeg"]
        if eeg.shape != (12, 8, 1114, 15):
            raise ValueError(f"Unexpected source tensor shape in {path.name}: {eeg.shape}")
        n_classes, channels, samples, trials = eeg.shape
        epochs.append(eeg.transpose(0, 3, 1, 2).reshape(-1, channels, samples).astype(np.float32))
        labels.append(np.repeat(np.arange(n_classes, dtype=np.int64), trials))
        groups.append(np.full(n_classes * trials, group, dtype=np.int64))
    return np.concatenate(epochs), np.concatenate(labels), np.concatenate(groups)


def prepare_segments(x):
    filters = butter(PROTOCOL["butterworth_order"], PROTOCOL["bandpass_hz"], btype="bandpass",
                     fs=PROTOCOL["sampling_hz"], output="sos")
    filtered = sosfiltfilt(filters, x, axis=-1)
    start = PROTOCOL["stimulus_onset_index_zero_based"]
    samples = filtered[..., start:start + SEGMENTS * TIME]
    return np.ascontiguousarray(samples.reshape(len(x), CHANNELS, SEGMENTS, TIME).transpose(0, 2, 1, 3), dtype=np.float32)


def bn(features):
    # Keras running-statistic momentum is 0.99; PyTorch uses the update weight.
    return nn.BatchNorm2d(features, eps=0.001, momentum=0.01)


class WaytowichEEGNet(nn.Module):
    def __init__(self):
        super().__init__()
        filters = PROTOCOL["filters"]
        depth = filters * PROTOCOL["depth_multiplier"]
        self.temporal = nn.Conv2d(1, filters, (1, PROTOCOL["temporal_kernel"]), bias=False)
        self.temporal_bn = bn(filters)
        self.spatial = nn.Conv2d(filters, depth, (CHANNELS, 1), groups=filters, bias=False)
        self.spatial_bn = bn(depth)
        self.depthwise = nn.Conv2d(depth, depth, (1, PROTOCOL["separable_kernel"]), groups=depth, bias=False)
        self.pointwise = nn.Conv2d(depth, filters, 1, bias=False)
        self.separable_bn = bn(filters)
        self.dropout = nn.Dropout(PROTOCOL["dropout"])
        self.head = nn.Linear(filters * (TIME // 32), PROTOCOL["n_classes"])
        for layer in (self.temporal, self.spatial, self.depthwise, self.pointwise, self.head):
            nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, sample):
        x = self.temporal_bn(self.temporal(self.pad(sample, PROTOCOL["temporal_kernel"])))
        x = self.spatial_bn(self.spatial(x))
        x = self.dropout(F.avg_pool2d(F.elu(x), (1, 4)))
        x = self.pointwise(self.depthwise(self.pad(x, PROTOCOL["separable_kernel"])))
        x = self.dropout(F.avg_pool2d(F.elu(self.separable_bn(x)), (1, 8)))
        return self.head(x.flatten(1))

    @staticmethod
    def pad(x, kernel_width):
        left = (kernel_width - 1) // 2
        return F.pad(x, (left, kernel_width - 1 - left, 0, 0))

    @torch.no_grad()
    def constrain_spatial(self):
        weight = self.spatial.weight
        # Keras DepthwiseConv2D max_norm uses axis=0, reducing over EEG channels.
        norms = torch.linalg.vector_norm(weight, dim=2, keepdim=True)
        weight.mul_(torch.clamp(PROTOCOL["spatial_max_norm"] / norms.clamp_min(1e-12), max=1.0))


def training_device(name):
    """Configure the deterministic settings used during training."""
    device = torch.device(name)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return device


def configure_model(seed, device):
    torch.manual_seed(seed)
    model = WaytowichEEGNet().to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["adam_lr"], eps=PROTOCOL["adam_eps"])
    return model, optimizer


def training_step(model, optimizer, x, y):
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x.contiguous(memory_format=torch.channels_last)), y)
    loss.backward()
    optimizer.step()
    model.constrain_spatial()
    return loss.detach()


@torch.inference_mode()
def trial_probabilities(model, trials):
    model.eval()
    batches = [model(batch.contiguous(memory_format=torch.channels_last)).softmax(dim=1)
               for batch in trials.split(PROTOCOL["batch_size"])]
    return torch.cat(batches).reshape(-1, SEGMENTS, len(LABELS)).mean(dim=1)


def fit_cell(segments, groups, y, cell, device):
    seed = cell["seed"]
    train_idx = np.flatnonzero(np.isin(groups, cell["train"]))
    valid_idx = np.flatnonzero(np.isin(groups, cell["valid"]))
    test_idx = np.flatnonzero(groups == cell["heldout"])
    train = segments[train_idx]
    mean = train.mean(axis=(0, 1, 3), dtype=np.float64)
    std = train.std(axis=(0, 1, 3), dtype=np.float64)
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid inner-training channel scale")

    def normalized(indices):
        x = (segments[indices] - mean[None, None, :, None]) / std[None, None, :, None]
        return torch.as_tensor(x.reshape(-1, 1, CHANNELS, TIME).astype(np.float32), device=device)

    train_x, valid_x = normalized(train_idx), normalized(valid_idx)
    train_y = torch.as_tensor(np.repeat(y[train_idx], SEGMENTS), device=device)
    valid_y = torch.as_tensor(y[valid_idx], device=device)
    model, optimizer = configure_model(seed, device)
    rng = np.random.default_rng(seed)
    batch_size = PROTOCOL["batch_size"]
    best_loss, best_state, best_step = float("inf"), None, None
    history = []
    batch_iter = iter(())
    for step in range(1, PROTOCOL["optimizer_steps"] + 1):
        batch = next(batch_iter, None)
        if batch is None:
            perm = rng.permutation(len(train_x))
            batch_iter = iter(np.split(perm, range(batch_size, len(perm), batch_size)))
            batch = next(batch_iter)
        batch = torch.as_tensor(batch, device=device)
        model.train()
        loss = training_step(model, optimizer, train_x[batch], train_y[batch])
        if step % PROTOCOL["validate_every_steps"] != 0:
            continue
        val_prob = trial_probabilities(model, valid_x)
        val_loss = -val_prob.gather(1, valid_y[:, None]).clamp_min(1e-12).log().mean().item()
        training_loss = loss.item()
        if not np.isfinite([val_loss, training_loss]).all():
            raise FloatingPointError(f"Nonfinite loss in {cell} at optimizer step {step}")
        history.append({"step": step, "train_batch_cross_entropy": training_loss, "val_trial_nll": val_loss})
        if val_loss < best_loss:
            best_loss, best_step = val_loss, step
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    probabilities = trial_probabilities(model, normalized(test_idx)).cpu().numpy()
    if probabilities.shape != (len(test_idx), len(LABELS)) or not np.isfinite(probabilities).all():
        raise FloatingPointError(f"Invalid held-out probabilities for {cell}")
    diagnostics = {"cell": cell, "channel_mean": mean.tolist(), "channel_sd": std.tolist(),
                   "selected_step": best_step, "selected_validation_loss": best_loss, "history": history}
    return test_idx, probabilities, best_state, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory containing s2.mat through s9.mat")
    parser.add_argument("--fold", type=int, choices=range(8), required=True)
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"], required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cell = next(cell for cell in PROTOCOL["cells"] if cell["fold"] == args.fold and cell["seed"] == args.seed)
    trials, labels, groups = load_trials(args.data_dir)
    indices, probabilities, _, diagnostics = fit_cell(
        prepare_segments(trials), groups, labels, cell, training_device(args.device)
    )
    print(json.dumps({"fold": args.fold, "seed": args.seed, "heldout": cell["heldout"],
                      "n_trials": len(indices), "accuracy": float((probabilities.argmax(1) == labels[indices]).mean()),
                      "selected_step": diagnostics["selected_step"]}, indent=2))


if __name__ == "__main__":
    main()
