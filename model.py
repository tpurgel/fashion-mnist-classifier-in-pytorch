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

# Step 4 - MLP
class MLP(nn.Module):
    def __init__(self, hidden1=300, hidden2=100, n_classes=10):
        super().__init__()
        # TODO: fc1 (784 -> hidden1), fc2 (hidden1 -> hidden2), out (hidden2 -> n_classes)
        self.fc1 = nn.Linear(784, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.out = nn.Linear(hidden2, n_classes)

    def forward(self, x):
        # TODO: flatten, ReLU after fc1 and fc2, return logits
        x = x.flatten(start_dim=1)      # (batch, 28, 28) -> (batch, 784)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)   

def count_parameters(model):
    # TODO: number of trainable parameters as an int
    return sum([p.numel() for p in model.parameters()])

# Step 5 - train_one_epoch
def train_one_epoch(model, loader, loss_fn, optimizer):
    # TODO: model.train(); per batch: zero_grad, forward, loss, backward, step; return mean batch loss.
    model.train()
    total_loss = 0
    counter = 0
    for xb, yb in loader:
        logits = model(xb)
        loss = loss_fn(logits, yb)
        total_loss += loss.item()
        counter += 1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return float(total_loss / counter)

# Step 6 - evaluate
@torch.no_grad()
def evaluate(model, loader, loss_fn):
    # TODO: eval mode + no_grad; return (mean loss over examples, accuracy) as floats.
    model.eval()
    total_loss, correct, n = 0, 0, 0

    for xb, yb in loader:
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
        n += len(yb)

    return total_loss / n, correct / n

# Step 7 - fit
def fit(model, loaders, epochs=5, lr=0.05, seed=42):
    # TODO: seeded SGD training with a validation pass per epoch; restore the best-val-accuracy weights; return history.
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    best_acc, best_epoch = -1, 0
    train_loss = []
    val_loss = []
    val_accuracy = []
    for epoch in range(epochs):
        train_loss.append(train_one_epoch(model, loaders["train"], loss_fn, optimizer))
        val_loss_, val_accuracy_ = evaluate(model, loaders["val"], loss_fn)
        val_loss.append(val_loss_)
        val_accuracy.append(val_accuracy_)

        if val_accuracy[-1] > best_acc:
            best_acc = val_accuracy[-1]
            best_epoch = epoch
            model_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(model_state)

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": val_accuracy,
        "best_epoch": best_epoch,
    }

# Step 8 - lr_range_test
def lr_range_test(make_model, loader, lrs, n_batches=20, seed=42):
    # TODO: fresh seeded model per lr; mean loss over the first n_batches; return {lr: loss}.
    hist = {}
    loss_fn = nn.CrossEntropyLoss()
    for lr in lrs:
        torch.manual_seed(seed)
        model = make_model()
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        model.train()
        losses = []

        for i, (xb, yb) in enumerate(loader):     
            if i == n_batches:                    
                break
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        hist[lr] = sum(losses) / len(losses)

    return hist

# Step 9 - random_search
import torch
def random_search(loaders, n_trials=4, epochs=2, seed=42):
    # TODO: seeded random configurations of (hidden1, hidden2, lr); fit each; return trials and the best.
    rng = np.random.default_rng(seed)
    trials = []

    for _ in range(n_trials):
        hidden1 = rng.choice([100, 200, 300])
        hidden2 = rng.choice([50, 100])
        lr = rng.choice([0.01, 0.05, 0.1])
        torch.manual_seed(seed)
        model = MLP(hidden1, hidden2)
        hist = fit(model, loaders, epochs, lr, seed)
        
        best_epoch = hist["best_epoch"]
        val_acc = hist["val_acc"][best_epoch]
        trials.append({
            "hidden1": hidden1,
            "hidden2": hidden2,
            "lr": lr,
            "val_acc": val_acc,
        })

    best = max(trials, key=lambda t: t["val_acc"])
    return {"trials": trials, "best": best}

# Step 10 - test_accuracy
def test_accuracy(model, loaders):
    # TODO: accuracy on loaders['test'] via evaluate.
    loss_fn = nn.CrossEntropyLoss()
    _, acc = evaluate(model, loaders["test"], loss_fn)

    return acc

# Step 11 - save_model
def save_model(model, path):
    # TODO: torch.save({'state_dict': ..., 'config': {'hidden1', 'hidden2', 'n_classes'}}, path)
    torch.save(({"state_dict": model.state_dict(), 
                "config": {"hidden1": model.fc1.out_features, 
                            "hidden2": model.fc2.out_features, 
                            "n_classes": model.out.out_features}
                }), 
                path)

def load_model(path):
    # TODO: rebuild MLP from the config, load the state dict, eval(), return it.
    conf = torch.load(path)
    model = MLP(**conf["config"])
    model.load_state_dict(conf["state_dict"])
    model.eval()

    return model

# Step 12 - predict_classes
CLASS_NAMES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

def predict_classes(model, images):
    # TODO: uint8 (n, 28, 28) -> float 0-1 -> standardize -> eval/no_grad -> class names.
    x = torch.tensor(images, dtype=torch.float32) / 255
    x = (x - 0.2860) / 0.3530

    model.eval()
    with torch.no_grad():
        logits = model(x)
    
    y = [CLASS_NAMES[i] for i in logits.argmax(1).tolist()]

    return y

