from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

ARTIFACTS = Path(__file__).resolve().parent.parent / 'artifacts'
CKPT_PATH = ARTIFACTS / 'model.pt'
RESULTS_PATH = ARTIFACTS / 'results.json'
SAMPLES_PATH = ARTIFACTS / 'samples.npz'

RANDOM_STATE = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

HIDDEN1, HIDDEN2 = 256, 128
EPOCHS = 12
BATCH_SIZE = 128
LR = 1e-3


# ── The model: a plain nn.Module, so __init__/forward/parameters are visible ──
class MLP(nn.Module):
    """784 → 256 → 128 → 10, ReLU activations. The classic MNIST multilayer
    perceptron — three nn.Linear layers wired up by hand in forward()."""

    def __init__(self, in_features=784, h1=HIDDEN1, h2=HIDDEN2, n_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, n_classes)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.2)     # regularization — closes the train/val gap

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        x = self.drop(self.act(self.fc2(x)))
        return self.fc3(x)          # raw logits — CrossEntropyLoss applies softmax

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ── Data ─────────────────────────────────────────────────────────────
def load_mnist():
    """MNIST as float tensors in [0,1]. Downloads + caches on first call via
    OpenML (no torchvision dependency)."""
    X, y = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto',
                        return_X_y=True)
    X = (X / 255.0).astype(np.float32)
    y = y.astype(np.int64)
    # Canonical split: first 60k train, last 10k test.
    return X[:60000], y[:60000], X[60000:], y[60000:]


# ── Train ────────────────────────────────────────────────────────────
def train_and_evaluate(progress=None) -> dict:
    torch.manual_seed(RANDOM_STATE)
    Xtr, ytr, Xte, yte = load_mnist()

    # Carve a validation set off the training data.
    n_val = 5000
    Xval, yval = Xtr[-n_val:], ytr[-n_val:]
    Xtr, ytr = Xtr[:-n_val], ytr[:-n_val]

    # Tensors → TensorDataset → DataLoader (the standard PyTorch data pipeline).
    train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    val_ds = TensorDataset(torch.from_numpy(Xval), torch.from_numpy(yval))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = MLP().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = []
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        # ── train phase ──
        model.train()
        running = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()          # clear last step's gradients
            logits = model(xb)             # forward pass
            loss = criterion(logits, yb)
            loss.backward()                # autograd fills .grad on every param
            optimizer.step()               # nudge params down the gradient
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_ds)

        # ── val phase ──
        model.eval()
        v_loss, v_correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits = model(xb)
                v_loss += criterion(logits, yb).item() * xb.size(0)
                v_correct += (logits.argmax(1) == yb).sum().item()
        val_loss = v_loss / len(val_ds)
        val_acc = v_correct / len(val_ds)
        history.append({'epoch': epoch, 'train_loss': round(train_loss, 4),
                        'val_loss': round(val_loss, 4), 'val_acc': round(val_acc, 4)})
        if progress:
            progress(epoch, EPOCHS, train_loss, val_loss, val_acc)

        if val_acc > best_val_acc:         # checkpoint the best model
            best_val_acc = val_acc
            ARTIFACTS.mkdir(exist_ok=True)
            torch.save(model.state_dict(), CKPT_PATH)

    # ── final test evaluation with the best checkpoint ──
    model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xte).to(DEVICE))
        preds = logits.argmax(1).cpu().numpy()
    test_acc = float((preds == yte).mean())
    cm = confusion_matrix(yte, preds, labels=list(range(10)))
    per_digit = [round(float(cm[i, i] / cm[i].sum()), 4) for i in range(10)]

    # Stash a few correctly-classified + misclassified test images for the gallery.
    correct_idx = np.where(preds == yte)[0][:16]
    wrong_idx = np.where(preds != yte)[0][:12]
    np.savez_compressed(
        SAMPLES_PATH,
        correct_x=Xte[correct_idx], correct_y=yte[correct_idx], correct_p=preds[correct_idx],
        wrong_x=Xte[wrong_idx], wrong_y=yte[wrong_idx], wrong_p=preds[wrong_idx])

    results = {
        'arch': [784, HIDDEN1, HIDDEN2, 10],
        'n_params': model.n_params(),
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE, 'lr': LR,
        'optimizer': 'Adam', 'loss': 'CrossEntropyLoss', 'device': str(DEVICE),
        'n_train': int(len(Xtr)), 'n_val': int(n_val), 'n_test': int(len(Xte)),
        'history': history,
        'best_val_acc': round(best_val_acc, 4),
        'test_acc': round(test_acc, 4),
        'test_error_pct': round((1 - test_acc) * 100, 2),
        'confusion': cm.tolist(),
        'per_digit_acc': per_digit,
        'worst_digit': int(np.argmin(per_digit)),
        'n_misclassified': int((preds != yte).sum()),
    }
    RESULTS_PATH.write_text(json.dumps(results), encoding='utf-8')
    _CACHE['model'] = None
    return results


# ── Inference ────────────────────────────────────────────────────────
_CACHE = {'model': None}


def get_model():
    if _CACHE['model'] is None:
        if not CKPT_PATH.exists():
            return None
        model = MLP().to(DEVICE)
        model.load_state_dict(torch.load(CKPT_PATH, map_location=DEVICE))
        model.eval()
        _CACHE['model'] = model
    return _CACHE['model']


def load_results():
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    return None


def is_ready() -> bool:
    return CKPT_PATH.exists()


def predict_pixels(pixels) -> dict:
    """pixels = flat list/array of 784 floats in [0,1] (a 28×28 image, MNIST
    orientation) → predicted digit + full softmax distribution."""
    model = get_model()
    if model is None:
        raise RuntimeError('Model not trained. Run: python manage.py train')
    x = torch.tensor(np.asarray(pixels, dtype=np.float32).reshape(1, 784)).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).cpu().numpy()[0]
    pred = int(probs.argmax())
    return {
        'prediction': pred,
        'confidence': round(float(probs[pred]), 4),
        'probabilities': [round(float(p), 4) for p in probs],
    }
