"""A Dataset for a table (W4, task Z4): one row on request.

The same three methods as every Dataset, including the image Dataset in W5; only __getitem__ changes.
Check it with:
    uv run pytest exercises/w04
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class Standardize:
    """x -> (x - mean) / std, with mean and std computed on the training part only (as StandardScaler in W1)."""

    def __init__(self, frame, features):
        feat_df = frame[features]
        mean_np = feat_df.mean(axis=0).to_numpy(dtype=np.float32)
        std_np = feat_df.std(axis=0, ddof=0).to_numpy(dtype=np.float32)

        self.mean = torch.tensor(mean_np, dtype=torch.float32)
        self.std = torch.tensor(std_np, dtype=torch.float32)

    def __call__(self, x):
        return (x - self.mean) / self.std


class TabularDataset(Dataset):
    """Rows of a pandas DataFrame as (features, target) pairs.

    frame: the DataFrame of one part (training, validation or test);
    features: the list of feature columns; target: the name of the target column;
    transform: applied to the feature tensor of every row (e.g. Standardize), or None.
    __getitem__ returns x of shape (len(features),) and y of shape (1,), both float32.
    """

    def __init__(self, frame, features, target, transform=None):
        self.transform = transform

        feat_np = frame[features].to_numpy(dtype=np.float32)
        self.features = torch.tensor(feat_np, dtype=torch.float32)

        target_np = frame[target].to_numpy(dtype=np.float32)
        if target_np.ndim == 1:
            target_np = target_np.reshape(-1, 1)
        self.target = torch.tensor(target_np, dtype=torch.float32)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):
        x = self.features[idx]
        y = self.target[idx]

        if self.transform is not None:
            x = self.transform(x)

        return x, y