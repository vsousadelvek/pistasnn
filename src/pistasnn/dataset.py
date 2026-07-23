"""Dataset PyTorch dos chips Sentinel-2 (4×128×128, uint16 → float32 [0,1])."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config

# Baseline de processamento ≥ 04.00 (jan/2022+): reflectância = (DN − 1000)/10⁴
BOA_OFFSET = 1000.0
BOA_SCALE = 10_000.0


class ChipsDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        samples = pd.read_parquet(config.LABELS / "samples.parquet")
        samples = samples[samples.split == split].reset_index(drop=True)
        exists = samples.id.map(lambda s: (config.CHIPS / f"{s}.npy").exists())
        self.df = samples[exists].reset_index(drop=True)
        self.augment = augment
        if len(self.df) == 0:
            raise RuntimeError(f"split '{split}' sem chips baixados — rode s2chips antes")

    def __len__(self) -> int:
        return len(self.df)

    def pos_weight(self) -> float:
        n_pos = int((self.df.label == 1).sum())
        n_neg = int((self.df.label == 0).sum())
        return n_neg / max(n_pos, 1)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        x = np.load(config.CHIPS / f"{row.id}.npy").astype(np.float32)
        x = np.clip((x - BOA_OFFSET) / BOA_SCALE, 0.0, 1.0)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
            if np.random.rand() < 0.5:
                x = x[:, ::-1, :]
            k = int(np.random.randint(4))
            if k:
                x = np.rot90(x, k, axes=(1, 2))
            x = x * np.float32(np.random.uniform(0.9, 1.1))
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(float(row.label))


def seed_worker(worker_id: int) -> None:
    """Evita augmentations idênticas entre workers do DataLoader."""
    seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(seed)
