"""
Fashion-MNIST Classifier in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_fashion_mnist
import gzip
import os
import tempfile
from urllib.request import urlopen

import numpy as np
import torch

def load_fashion_mnist(n_train=10000, n_test=2000):
    BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    cache_dir = os.path.join(tempfile.gettempdir(), "fashion_mnist")
    os.makedirs(cache_dir, exist_ok=True)

    def load_idx(filename, offset):
        path = os.path.join(cache_dir, filename)
        if not os.path.exists(path):
            with urlopen(BASE_URL + filename, timeout=30) as r:
                content = r.read()
            with open(path, "wb") as f:
                f.write(content)
        with gzip.open(path, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)

    def images(filename, n):
        x = load_idx(filename, 16).reshape(-1, 28, 28)[:n]
        return torch.from_numpy(x.copy()).to(torch.float32) / 255

    def labels(filename, n):
        y = load_idx(filename, 8)[:n]
        return torch.from_numpy(y.copy()).to(torch.int64)

    return {
        "X_train": images("train-images-idx3-ubyte.gz", n_train),
        "y_train": labels("train-labels-idx1-ubyte.gz", n_train),
        "X_test":  images("t10k-images-idx3-ubyte.gz", n_test),
        "y_test":  labels("t10k-labels-idx1-ubyte.gz", n_test),
    }

# Step 2 - FashionDataset
class FashionDataset(Dataset):
    def __init__(self, X, y, mean=0.2860, std=0.3530):
        # TODO: store X, y, mean, std
        self.mean = mean
        self.std = std
        self.X = X
        self.y = y


    def __len__(self):
        # TODO
        return len(self.y)

    def __getitem__(self, i):
        # TODO: ((X[i] - mean) / std, y[i])
        return ((self.X[i] - self.mean) / self.std, self.y[i])

# Step 3 - make_loaders
def make_loaders(data, batch_size=64, val_size=2000, seed=42):
    # TODO: last val_size training images -> validation; seeded shuffled train loader; return loaders + sizes.
    g = torch.Generator().manual_seed(seed)
    train_split = len(data["X_train"]) - val_size
    X_train = data["X_train"][:train_split]
    y_train = data["y_train"][:train_split]
    X_val = data["X_train"][train_split:]
    y_val = data["y_train"][train_split:]

    return {
        "train": DataLoader(FashionDataset(X_train, y_train), batch_size=batch_size, shuffle=True, generator=g),
        "val": DataLoader(FashionDataset(X_val, y_val), batch_size=batch_size, shuffle=False),
        "test": DataLoader(FashionDataset(data["X_test"], data["y_test"]), batch_size=batch_size, shuffle=False),
        "sizes": (len(y_train), len(y_val), len(data["y_test"]))
    }

# Step 4 - MLP (not yet solved)
# TODO: implement

# Step 5 - train_one_epoch (not yet solved)
# TODO: implement

# Step 6 - evaluate (not yet solved)
# TODO: implement

# Step 7 - fit (not yet solved)
# TODO: implement

# Step 8 - lr_range_test (not yet solved)
# TODO: implement

# Step 9 - random_search (not yet solved)
# TODO: implement

# Step 10 - test_accuracy (not yet solved)
# TODO: implement

# Step 11 - save_model (not yet solved)
# TODO: implement

# Step 12 - predict_classes (not yet solved)
# TODO: implement

