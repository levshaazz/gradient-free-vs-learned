"""
VQ-VAE tokenizer for EEG signals.

1D convolutional Vector Quantized Variational Autoencoder.
Encoder maps sliding windows of EEG → continuous latent → quantized codebook entry.
Discrete codes form the token sequence.

v3 fixes:
- Aggressive codebook reset: track cumulative usage, reset codes below threshold every N steps
- Global z-normalization (per-channel) instead of per-window — preserves amplitude info
- Entropy-based auxiliary loss to encourage codebook utilization
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional

from .base import BaseTokenizer
from ..config import DEVICE, BATCH_SIZE, DEFAULT_N_BINS, DEFAULT_QUANT_METHOD
from ..quantization import quantize
from ..utils import get_logger

logger = get_logger("vqvae")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:
    class VectorQuantizerEMA(nn.Module):
        """Vector quantization with EMA codebook updates + aggressive dead code reset."""

        def __init__(self, n_codes: int, code_dim: int,
                     commitment_cost: float = 0.25, decay: float = 0.99,
                     reset_threshold: float = 1.0, reset_every: int = 100):
            super().__init__()
            self.n_codes = n_codes
            self.code_dim = code_dim
            self.commitment_cost = commitment_cost
            self.decay = decay
            self.reset_threshold = reset_threshold
            self.reset_every = reset_every
            self._initialized = False
            self._step = 0

            self.register_buffer('codebook', torch.randn(n_codes, code_dim))
            self.register_buffer('ema_count', torch.ones(n_codes))
            self.register_buffer('ema_weight', self.codebook.clone())
            # Track cumulative usage for reset decisions
            self.register_buffer('cumulative_count', torch.zeros(n_codes))

        def _init_codebook(self, flat: torch.Tensor):
            """Initialize codebook from encoder outputs (k-means++ style)."""
            n = flat.shape[0]
            if n < self.n_codes:
                idx = torch.randint(0, n, (self.n_codes,), device=flat.device)
                self.codebook.copy_(flat[idx] + 0.01 * torch.randn_like(self.codebook))
            else:
                # k-means++ initialization
                idx = [torch.randint(0, n, (1,)).item()]
                for _ in range(self.n_codes - 1):
                    dists = torch.cdist(flat, flat[idx]).min(dim=1).values
                    probs = dists / (dists.sum() + 1e-8)
                    idx.append(torch.multinomial(probs, 1).item())
                self.codebook.copy_(flat[idx])
            self.ema_weight.copy_(self.codebook.clone())
            self.ema_count.fill_(1.0)
            self.cumulative_count.zero_()
            self._initialized = True

        def forward(self, z: torch.Tensor):
            """z: (B, D, T) → quantized, loss, indices"""
            z_perm = z.permute(0, 2, 1).contiguous()  # (B, T, D)
            flat = z_perm.reshape(-1, self.code_dim)

            if self.training and not self._initialized:
                self._init_codebook(flat.detach())

            # Distances
            d = (flat.pow(2).sum(1, keepdim=True)
                 - 2 * flat @ self.codebook.t()
                 + self.codebook.pow(2).sum(1, keepdim=True).t())

            indices = d.argmin(dim=1)
            quantized_flat = self.codebook[indices]
            quantized = quantized_flat.view_as(z_perm).permute(0, 2, 1)

            if self.training:
                onehot = F.one_hot(indices, self.n_codes).float()
                new_counts = onehot.sum(0)
                self.ema_count.mul_(self.decay).add_(new_counts, alpha=1 - self.decay)
                dw = onehot.t() @ flat
                self.ema_weight.mul_(self.decay).add_(dw, alpha=1 - self.decay)
                n = self.ema_count.unsqueeze(1).clamp(min=1e-5)
                self.codebook.copy_(self.ema_weight / n)

                # Track cumulative usage
                self.cumulative_count += new_counts
                self._step += 1

                # Periodic aggressive reset: replace under-used codes
                if self._step % self.reset_every == 0:
                    avg_usage = self.cumulative_count.sum() / self.n_codes
                    dead = self.cumulative_count < (avg_usage * self.reset_threshold)
                    n_dead = dead.sum().item()
                    if n_dead > 0 and flat.shape[0] > 0:
                        # Sample from high-error encoder outputs
                        with torch.no_grad():
                            errors = (flat - self.codebook[indices]).pow(2).sum(1)
                            # Prefer replacing with poorly-reconstructed inputs
                            probs = errors / (errors.sum() + 1e-8)
                            replace_idx = torch.multinomial(probs,
                                min(n_dead, flat.shape[0]), replacement=False)
                        noise = 0.02 * torch.randn(len(replace_idx), self.code_dim,
                                                     device=flat.device)
                        self.codebook[dead][:len(replace_idx)] = \
                            flat[replace_idx].detach() + noise
                        self.ema_weight[dead][:len(replace_idx)] = \
                            self.codebook[dead][:len(replace_idx)].clone()
                        self.ema_count[dead] = 1.0
                        logger.debug(f"Step {self._step}: reset {n_dead} dead codes "
                                     f"(threshold={avg_usage * self.reset_threshold:.1f})")
                    self.cumulative_count.zero_()

            # Loss: commitment + entropy bonus for utilization
            commitment_loss = F.mse_loss(z, quantized.detach())
            vq_loss = self.commitment_cost * commitment_loss

            # Entropy bonus: encourage uniform codebook usage
            if self.training:
                avg_probs = F.one_hot(indices, self.n_codes).float().mean(0)
                entropy = -(avg_probs * (avg_probs + 1e-10).log()).sum()
                max_entropy = np.log(self.n_codes)
                # Reward high entropy (uniform utilization): subtract penalty for low entropy
                vq_loss = vq_loss + 0.1 * (1.0 - entropy / max_entropy)

            # Straight-through
            quantized_st = z + (quantized - z).detach()
            return quantized_st, vq_loss, indices.view(z_perm.shape[0], z_perm.shape[1])

    class VQVAE1D(nn.Module):
        """1D VQ-VAE for EEG windows — produces one code per window."""

        def __init__(self, code_dim: int = 32, n_codes: int = 256,
                     window_size: int = 64):
            super().__init__()
            self.window_size = window_size
            self.code_dim = code_dim

            # Encoder: conv → flatten → project to code_dim
            # No aggressive pooling — preserve information for VQ
            self.encoder = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=7, stride=1, padding=3),
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),  # W/2
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.Conv1d(64, 64, kernel_size=5, stride=2, padding=2),  # W/4
                nn.BatchNorm1d(64),
                nn.GELU(),
            )
            # Flatten encoder output → project to code_dim
            enc_out_len = window_size // 4
            self.enc_proj = nn.Linear(64 * enc_out_len, code_dim)

            self.vq = VectorQuantizerEMA(n_codes, code_dim)

            # Decoder: project back → transposed conv
            self.dec_proj = nn.Linear(code_dim, 64 * enc_out_len)
            self.dec_out_len = enc_out_len
            self.decoder = nn.Sequential(
                nn.ConvTranspose1d(64, 64, kernel_size=4, stride=2, padding=1),  # W/2
                nn.BatchNorm1d(64),
                nn.GELU(),
                nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),  # W
                nn.BatchNorm1d(32),
                nn.GELU(),
                nn.Conv1d(32, 1, kernel_size=7, stride=1, padding=3),
            )

        def forward(self, x: torch.Tensor):
            """x: (B, window_size) → recon, vq_loss, indices"""
            B = x.shape[0]
            x_in = x.unsqueeze(1)  # (B, 1, W)
            z_conv = self.encoder(x_in)  # (B, 64, W/4)
            z_flat = z_conv.reshape(B, -1)  # (B, 64*W/4)
            z = self.enc_proj(z_flat)  # (B, code_dim)

            # VQ expects (B, D, T) — add time dim
            z_3d = z.unsqueeze(-1)  # (B, code_dim, 1)
            z_q, vq_loss, indices = self.vq(z_3d)

            # Decode
            z_q_flat = z_q.squeeze(-1)  # (B, code_dim)
            dec_in = self.dec_proj(z_q_flat).view(B, 64, self.dec_out_len)
            recon = self.decoder(dec_in)  # (B, 1, ~W)
            recon = recon[:, 0, :x.shape[1]]  # trim to exact window size
            return recon, vq_loss, indices.squeeze(-1)

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            x_in = x.unsqueeze(1)
            z_conv = self.encoder(x_in)
            z_flat = z_conv.reshape(B, -1)
            z = self.enc_proj(z_flat).unsqueeze(-1)
            _, _, indices = self.vq(z)
            return indices.squeeze(-1)


class VQVAETokenizer(BaseTokenizer):
    """VQ-VAE learned tokenizer for EEG signals."""

    name = "VQ-VAE"

    def __init__(self, window_size: int = 64, code_dim: int = 64,
                 n_epochs_train: int = 50, lr: float = 3e-4):
        if not _HAS_TORCH:
            raise ImportError("VQ-VAE requires PyTorch")
        self._model: Optional[VQVAE1D] = None
        self._n_codes: int = 256
        self._window_size = window_size
        self._code_dim = code_dim
        self._n_epochs_train = n_epochs_train
        self._lr = lr
        # Global normalization stats (fit on training data)
        self._global_mean: Optional[float] = None
        self._global_std: Optional[float] = None

    def _fit_global_norm(self, data: np.ndarray) -> None:
        """Fit global normalization from training data."""
        self._global_mean = float(np.mean(data))
        self._global_std = float(np.std(data)) + 1e-8

    def _apply_global_norm(self, data: np.ndarray) -> np.ndarray:
        """Apply global z-normalization using fitted mean/std.

        Uses global stats from _fit_global_norm to preserve cross-window
        amplitude differences. Falls back to per-window z-norm if global
        stats have not been fitted.
        """
        if self._global_mean is not None and self._global_std is not None:
            return (data - self._global_mean) / self._global_std
        # Fallback: per-window normalization if global stats not fitted
        mean = data.mean(axis=-1, keepdims=True)
        std = data.std(axis=-1, keepdims=True) + 1e-8
        return (data - mean) / std

    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64) -> None:
        """API compatibility — trains on integer sequences as float."""
        self._n_codes = vocab_size
        all_windows = []
        for seq in sequences:
            arr = np.array(seq, dtype=np.float32)
            n_w = len(arr) // self._window_size
            if n_w > 0:
                windows = arr[:n_w * self._window_size].reshape(n_w, self._window_size)
                all_windows.append(windows)
        if not all_windows:
            logger.warning("No training windows")
            return
        X = np.concatenate(all_windows, axis=0)
        self._fit_global_norm(X)
        X = self._apply_global_norm(X)
        self._init_and_train(X)

    def train_on_epochs(self, epochs: np.ndarray) -> None:
        """Train directly on raw float EEG epochs (n_trials, n_ch, n_time)."""
        n_trials, n_ch, n_time = epochs.shape
        if n_time < self._window_size:
            self._window_size = max(8, n_time // 4)

        flat = epochs.reshape(-1, n_time)
        n_w = n_time // self._window_size
        all_windows = flat[:, :n_w * self._window_size].reshape(-1, self._window_size)

        # Global normalization — preserves amplitude differences between windows
        self._fit_global_norm(all_windows)
        all_windows = self._apply_global_norm(all_windows)

        MAX_WINDOWS = 100_000
        if len(all_windows) > MAX_WINDOWS:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(all_windows), MAX_WINDOWS, replace=False)
            all_windows = all_windows[idx]

        self._init_and_train(all_windows)

    def _init_and_train(self, X: np.ndarray) -> None:
        """Initialize model and train on window matrix."""
        self._model = VQVAE1D(
            window_size=self._window_size,
            code_dim=self._code_dim,
            n_codes=self._n_codes,
        )
        self._model.to(DEVICE)

        dataset = torch.utils.data.TensorDataset(
            torch.tensor(X, dtype=torch.float32))
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=len(X) > BATCH_SIZE)

        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self._lr,
                                       weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self._n_epochs_train)

        # AMP for faster training on CUDA
        use_amp = (DEVICE == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        # Early stopping config
        MIN_EPOCHS = 10
        PATIENCE = 5
        MIN_DELTA = 1e-4
        best_recon_loss = float('inf')
        best_state_dict = None
        epochs_no_improve = 0

        self._model.train()
        for epoch in range(self._n_epochs_train):
            total_recon = 0.0
            total_vq = 0.0
            n_batches = 0
            for (batch,) in loader:
                batch = batch.to(DEVICE)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        recon, vq_loss, _ = self._model(batch)
                        recon_loss = F.mse_loss(recon, batch)
                        loss = recon_loss + vq_loss
                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    recon, vq_loss, _ = self._model(batch)
                    recon_loss = F.mse_loss(recon, batch)
                    loss = recon_loss + vq_loss
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                    optimizer.step()
                total_recon += recon_loss.item()
                total_vq += vq_loss.item()
                n_batches += 1
            scheduler.step()

            avg_recon = total_recon / max(n_batches, 1)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(f"VQ-VAE epoch {epoch+1}/{self._n_epochs_train}: "
                           f"recon={avg_recon:.4f}, "
                           f"vq={total_vq/max(n_batches,1):.4f}")

            # Early stopping: track best recon loss and save state
            if avg_recon < best_recon_loss - MIN_DELTA:
                best_recon_loss = avg_recon
                best_state_dict = {k: v.clone() for k, v in
                                   self._model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epoch + 1 >= MIN_EPOCHS and epochs_no_improve >= PATIENCE:
                logger.info(f"VQ-VAE early stopping at epoch {epoch+1} "
                           f"(best recon={best_recon_loss:.4f}, "
                           f"no improvement for {PATIENCE} epochs)")
                break

        # Restore best model state
        if best_state_dict is not None:
            self._model.load_state_dict(best_state_dict)
        self._model.eval()

        # Log codebook utilization
        with torch.no_grad():
            sample = torch.tensor(X[:min(len(X), 2048)], dtype=torch.float32, device=DEVICE)
            codes = self._model.encode(sample)
            unique = len(torch.unique(codes))
            logger.info(f"Codebook utilization: {unique}/{self._n_codes} codes used "
                        f"({100*unique/self._n_codes:.1f}%)")

    def encode_epochs(self, epochs: np.ndarray) -> list[list[int]]:
        """Encode raw float EEG epochs → list of code sequences (batched)."""
        assert self._model is not None
        self._model.eval()
        n_trials, n_ch, n_time = epochs.shape
        flat = epochs.reshape(-1, n_time)  # (n_trials*n_ch, n_time)

        # B13 fix: adapt window_size if input n_time is shorter than training
        ws = self._window_size
        if n_time < ws:
            ws = max(8, n_time // 4)
            logger.warning(f"encode_epochs: n_time={n_time} < window_size="
                           f"{self._window_size}, adjusting to {ws}")

        n_w = n_time // ws

        # B12 fix: if no windows fit, return empty sequences
        if n_w == 0:
            logger.warning(f"encode_epochs: n_time={n_time} too short for "
                           f"window_size={ws}, returning empty sequences")
            return [[] for _ in range(flat.shape[0])]

        # Reshape all signals into windows at once: (n_signals, n_w, win_size)
        all_windows = flat[:, :n_w * ws].reshape(-1, n_w, ws)
        # Merge signal and window dims: (n_signals * n_w, win_size)
        all_windows_flat = all_windows.reshape(-1, ws)
        all_windows_flat = self._apply_global_norm(all_windows_flat)

        # Batch encode all windows at once
        n_total_windows = all_windows_flat.shape[0]
        batch_size = min(BATCH_SIZE * 4, n_total_windows)  # larger batches for inference
        all_codes = []
        with torch.no_grad():
            for start in range(0, n_total_windows, batch_size):
                end = min(start + batch_size, n_total_windows)
                t = torch.tensor(all_windows_flat[start:end],
                                 dtype=torch.float32, device=DEVICE)
                codes = self._model.encode(t).cpu().numpy()
                all_codes.append(codes)

        # Concatenate and reshape back to (n_signals, n_w)
        all_codes_arr = np.concatenate(all_codes, axis=0).reshape(flat.shape[0], n_w)

        # Convert to list of lists
        return [all_codes_arr[i].tolist() for i in range(all_codes_arr.shape[0])]

    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        assert self._model is not None
        self._model.eval()
        results = []
        with torch.no_grad():
            for seq in sequences:
                arr = np.array(seq, dtype=np.float32)
                n_w = len(arr) // self._window_size
                if n_w == 0:
                    results.append([0])
                    continue
                windows = arr[:n_w * self._window_size].reshape(n_w, self._window_size)
                windows = self._apply_global_norm(windows)
                t = torch.tensor(windows, dtype=torch.float32, device=DEVICE)
                codes = self._model.encode(t).cpu().numpy().tolist()
                results.append(codes)
        return results

    def histograms(self, epochs: np.ndarray,
                   method: str = DEFAULT_QUANT_METHOD,
                   n_bins: int = DEFAULT_N_BINS,
                   log_transform: bool = False,
                   precomputed_codes=None) -> np.ndarray:
        """Override: encode raw epochs directly through VQ-VAE (vectorized)."""
        n_trials, n_ch, n_time = epochs.shape
        V = self.get_vocab_size()
        n_total = n_trials * n_ch

        encoded = self.encode_epochs(epochs)

        # Vectorized histogram via np.bincount (same pattern as base.py)
        row_idx_list: list[np.ndarray] = []
        col_idx_list: list[np.ndarray] = []
        for idx, codes in enumerate(encoded):
            if not codes:
                continue
            arr = np.asarray(codes, dtype=np.int32)
            arr = arr[(arr >= 0) & (arr < V)]
            if len(arr) > 0:
                row_idx_list.append(np.full(len(arr), idx, dtype=np.int32))
                col_idx_list.append(arr)

        if row_idx_list:
            rows = np.concatenate(row_idx_list).astype(np.int64)
            cols = np.concatenate(col_idx_list).astype(np.int64)
            flat_idx = rows * V + cols
            counts_flat = np.bincount(flat_idx, minlength=n_total * V)
            histograms = counts_flat[:n_total * V].reshape(
                n_trials, n_ch, V).astype(np.float32)
        else:
            histograms = np.zeros((n_trials, n_ch, V), dtype=np.float32)

        # L1-normalise per channel
        sums = histograms.sum(axis=-1, keepdims=True)
        histograms = histograms / (sums + 1e-10)

        if log_transform:
            histograms = np.log1p(histograms * 1000)

        return histograms.reshape(n_trials, -1)

    def get_vocab_size(self) -> int:
        return self._n_codes

    def save(self, path: str | Path) -> None:
        assert self._model is not None
        torch.save({
            "model_state_dict": self._model.state_dict(),
            "n_codes": self._n_codes,
            "window_size": self._window_size,
            "code_dim": self._code_dim,
            "global_mean": self._global_mean,
            "global_std": self._global_std,
        }, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "VQVAETokenizer":
        checkpoint = torch.load(str(path), map_location=DEVICE, weights_only=False)
        tok = cls(
            window_size=checkpoint["window_size"],
            code_dim=checkpoint["code_dim"],
        )
        tok._n_codes = checkpoint["n_codes"]
        tok._global_mean = checkpoint.get("global_mean")
        tok._global_std = checkpoint.get("global_std")
        tok._model = VQVAE1D(
            window_size=checkpoint["window_size"],
            code_dim=checkpoint["code_dim"],
            n_codes=checkpoint["n_codes"],
        )
        tok._model.load_state_dict(checkpoint["model_state_dict"])
        tok._model.to(DEVICE)
        tok._model.eval()
        return tok

    def _state_fingerprint(self) -> str:
        if self._model is None:
            return "VQVAE_untrained"
        import hashlib
        params = []
        for p in self._model.parameters():
            params.append(p.data.cpu().numpy().tobytes()[:64])
        return hashlib.md5(b"".join(params)).hexdigest()
