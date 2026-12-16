"""Stage 1 LSTM autoencoder (M6, docs/02 section 4.4): learns normal driving, scores abnormality.

Trained only on normal windows. The abnormality score of a window is its reconstruction error
`e` = mean squared error over the entries that exist (available steps, non-NaN features), in
normalized units. This first version works on the raw motion features `x_m`; the variant on
fused embeddings `z` (docs/02 4.4 "run both") needs the fusion model (P3).

Encoder: LSTM over `[x_m, nan_m, mask_m]`, its last hidden state -> latent vector.
Decoder: the latent vector, repeated over the window, plus a learned step embedding -> LSTM ->
linear back to the 14 features. A bottleneck smaller than the input forces it to keep only
the regular structure of the windows it was trained on.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from driverisk.data import schema as S


class LSTMAutoencoder(nn.Module):
    def __init__(self, hidden: int = 32, latent: int = 16, max_len: int = S.WINDOW_STEPS) -> None:
        super().__init__()
        self.encoder = nn.LSTM(2 * S.DM + 1, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.step = nn.Parameter(torch.zeros(1, max_len, latent))
        nn.init.normal_(self.step, std=0.02)
        self.decoder = nn.LSTM(latent, hidden, batch_first=True)
        self.out = nn.Linear(hidden, S.DM)

    def forward(self, x_m: Tensor, nan_m: Tensor, mask_m: Tensor) -> Tensor:
        """`x_m [B, T, 14]` normalized, NaN already 0 -> reconstruction `[B, T, 14]`."""
        m = mask_m[..., None].to(x_m.dtype)
        _, (h_n, _) = self.encoder(torch.cat([x_m * m, nan_m.to(x_m.dtype), m], dim=-1))
        z = self.to_latent(h_n[-1])  # [B, latent]
        t = x_m.shape[1]
        h, _ = self.decoder(z[:, None, :].expand(-1, t, -1) + self.step[:, :t])
        return self.out(h)


def valid_entries(nan_m: Tensor, mask_m: Tensor) -> Tensor:
    """`[B, T, 14]` bool: the entries the error is computed on (available step, value present)."""
    return mask_m[..., None] & ~nan_m


def window_errors(recon: Tensor, x_m: Tensor, nan_m: Tensor, mask_m: Tensor) -> Tensor:
    """Per-window mean squared error over valid entries `[B]`; NaN for a window with none."""
    valid = valid_entries(nan_m, mask_m).to(recon.dtype)
    sq = (recon - x_m) ** 2 * valid
    n = valid.sum(dim=(1, 2))
    return torch.where(n > 0, sq.sum(dim=(1, 2)) / n.clamp(min=1.0), torch.full_like(n, torch.nan))


def masked_mse(recon: Tensor, x_m: Tensor, nan_m: Tensor, mask_m: Tensor) -> Tensor:
    """Training loss: mean squared error over all valid entries of the batch."""
    valid = valid_entries(nan_m, mask_m).to(recon.dtype)
    return ((recon - x_m) ** 2 * valid).sum() / valid.sum().clamp(min=1.0)
