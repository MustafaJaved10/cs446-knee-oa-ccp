"""
CS446 Member 3 Gate 2: PyTorch MLP for M-7.

WHAT:
    A PyTorch Multi-Layer Perceptron for 5 KL grades (0-4).
    Architecture: input -> 128 -> 64 -> 5, with BatchNorm and Dropout.

WHY:
    Gate 1 proved backpropagation manually with NumPy. Gate 2 uses a real
    deep-learning framework. Later this same code will train on Member 1
    handcrafted features from the frozen split.

IMPORTANT:
    Default run uses synthetic practice data, not knee X-rays.
    Final knee training must wait for Member 1 frozen split/features.
    Scaling is fitted on TRAIN only to avoid data leakage.
"""

import argparse
import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
NUM_CLASSES = 5


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_practice_data(seed=SEED):
    """Synthetic 5-class practice data: 20 features per sample."""
    rng = np.random.default_rng(seed)
    input_dim = 20
    samples_per_class = 200
    centres = rng.normal(0, 2.0, size=(NUM_CLASSES, input_dim))

    X_list, y_list = [], []
    for grade in range(NUM_CLASSES):
        X_list.append(
            centres[grade]
            + rng.normal(0, 1.0, size=(samples_per_class, input_dim))
        )
        y_list.append(np.full(samples_per_class, grade, dtype=np.int64))

    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list)
    return X, y


def stratified_split(X, y, seed=SEED):
    """Split practice data into train/val/test while keeping class ratios."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for grade in range(NUM_CLASSES):
        idx = np.where(y == grade)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train:n_train + n_val])
        test_idx.extend(idx[n_train + n_val:])

    def take(indices):
        indices = np.array(indices)
        rng.shuffle(indices)
        return X[indices], y[indices]

    return take(train_idx), take(val_idx), take(test_idx)


def load_npz_features(path):
    """
    Load real Member 1 features later.

    Expected NPZ keys:
        X_train, y_train, X_val, y_val, X_test, y_test
    Optional keys:
        test_ids
    """
    data = np.load(path, allow_pickle=False)
    required = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing NPZ keys: {missing}")

    train = (data["X_train"].astype(np.float32), data["y_train"].astype(np.int64))
    val = (data["X_val"].astype(np.float32), data["y_val"].astype(np.int64))
    test = (data["X_test"].astype(np.float32), data["y_test"].astype(np.int64))
    test_ids = data["test_ids"] if "test_ids" in data else None
    return train, val, test, test_ids


def standardize(train_X, val_X, test_X):
    """Fit mean/std on train only. Why: prevents test leakage."""
    mean = train_X.mean(axis=0, keepdims=True)
    std = train_X.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (
        ((train_X - mean) / std).astype(np.float32),
        ((val_X - mean) / std).astype(np.float32),
        ((test_X - mean) / std).astype(np.float32),
    )


class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, hidden1=128, hidden2=64, dropout=0.30):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, NUM_CLASSES),
        )

    def forward(self, x):
        return self.network(x)


def make_loader(X, y, batch_size=64, shuffle=False):
    dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def class_weights(y_train, device):
    """Give rare grades more weight. Why: KL4 is rare in real K3 data."""
    counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (NUM_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    all_true, all_pred, all_probs = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            probs = torch.softmax(logits, dim=1)

            total_loss += loss.item() * len(y_batch)
            total += len(y_batch)
            all_true.extend(y_batch.cpu().numpy().tolist())
            all_pred.extend(torch.argmax(probs, dim=1).cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    probs = np.array(all_probs)
    accuracy = float(np.mean(y_true == y_pred))

    recalls = []
    for grade in range(NUM_CLASSES):
        mask = y_true == grade
        recalls.append(float(np.mean(y_pred[mask] == grade)) if mask.any() else 0.0)
    balanced_accuracy = float(np.mean(recalls))

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "recalls": recalls,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def save_predictions(path, y_true, y_pred, probs, image_ids=None, dataset="practice"):
    """Save Member 4 format: image_id,y_true,y_pred,prob_0..prob_4,dataset."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if image_ids is None:
        image_ids = [f"practice_{i:04d}" for i in range(len(y_true))]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image_id", "y_true", "y_pred",
             "prob_0", "prob_1", "prob_2", "prob_3", "prob_4", "dataset"]
        )
        for image_id, true_grade, pred_grade, row_probs in zip(
            image_ids, y_true, y_pred, probs
        ):
            writer.writerow(
                [str(image_id), int(true_grade), int(pred_grade)]
                + [f"{float(p):.6f}" for p in row_probs]
                + [dataset]
            )
    print(f"Predictions saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default=None,
                        help="Optional NPZ file with real frozen-split features")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--save-predictions", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CS446 Member 3 Gate 2 - PyTorch MLP")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")

    if args.features:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), test_ids = \
            load_npz_features(args.features)
        dataset_name = "k3_test"
        print(f"Loaded real features: {args.features}")
    else:
        X, y = make_practice_data()
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = \
            stratified_split(X, y)
        test_ids = None
        dataset_name = "practice"
        print("Using synthetic practice data. This is NOT a knee result.")

    X_train, X_val, X_test = standardize(X_train, X_val, X_test)

    print(f"Train shape: {X_train.shape}")
    print(f"Val shape:   {X_val.shape}")
    print(f"Test shape:  {X_test.shape}")
    print(f"Train class counts: {np.bincount(y_train, minlength=NUM_CLASSES).tolist()}")

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val)
    test_loader = make_loader(X_test, y_test)

    model = PyTorchMLP(input_dim=X_train.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(y_train, device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    best_state = None
    patience = 12
    bad_epochs = 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        val = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["loss"])

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch}: val_loss={val['loss']:.4f}, "
                f"val_acc={val['accuracy']:.4f}, "
                f"val_balanced_acc={val['balanced_accuracy']:.4f}"
            )

        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test = evaluate(model, test_loader, criterion, device)
    elapsed = time.time() - start
    parameters = sum(p.numel() for p in model.parameters())

    print("\nGate 2 result")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Test loss: {test['loss']:.4f}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test['balanced_accuracy']:.4f}")
    print("Per-grade recall: " + ", ".join(
        f"KL{g}={test['recalls'][g]:.4f}" for g in range(NUM_CLASSES)
    ))
    print(f"Parameters: {parameters:,}")
    print(f"Training time seconds: {elapsed:.2f}")

    if args.save_predictions:
        save_predictions(
            args.save_predictions,
            test["y_true"],
            test["y_pred"],
            test["probs"],
            image_ids=test_ids,
            dataset=dataset_name,
        )

    print("\nGate 2 success means PyTorch training ran, validation selected")
    print("the best model, and test metrics were reported honestly.")


if __name__ == "__main__":
    main()