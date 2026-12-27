"""
CS446 Member 3 Gate 3: Custom CNN for M-8.

WHAT:
    A custom Convolutional Neural Network with 3 convolution blocks.
    Input: grayscale image. Output: 5 KL grades (0-4).

WHY:
    CNN learns image patterns directly from X-rays, unlike MLP which needs
    handcrafted features. This is the main custom image model before
    ResNet-18 fine-tuning in Gate 4.

RUN MODES:
    1. Practice smoke test on PC CPU:
         python neural/custom_cnn.py
       Uses synthetic 64x64 images. This is NOT a knee result.

    2. Real training on Colab GPU later:
         python neural/custom_cnn.py --manifest split_manifest.csv \
             --image-root /content/knee_data --epochs 40 \
             --save-predictions evaluation/predictions/custom_cnn_test.csv \
             --save-checkpoint custom_cnn_best.pt

MANIFEST FORMAT:
    image_id,image_path,grade,split
    split values: train, val, test

IMPORTANT:
    Final knee training must wait for Member 1 frozen split and patient
    leakage audit. Never train/tune on K3 test or K4.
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
from torch.utils.data import DataLoader, Dataset


SEED = 42
NUM_CLASSES = 5


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PracticeImageDataset(Dataset):
    """Synthetic grayscale images with a class-specific bright band."""

    def __init__(self, split="train", samples_per_class=100, image_size=64):
        self.samples = []
        rng = np.random.default_rng(SEED + hash(split) % 1000)
        for grade in range(NUM_CLASSES):
            for i in range(samples_per_class):
                image = rng.normal(0.15, 0.05, size=(image_size, image_size))
                band_y = 8 + grade * 11 + rng.integers(-2, 3)
                image[band_y:band_y + 5, 8:56] += 0.65
                image = np.clip(image, 0, 1).astype(np.float32)
                self.samples.append((image, grade, f"practice_{split}_{grade}_{i}"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, grade, image_id = self.samples[index]
        x = torch.from_numpy(image).unsqueeze(0)
        x = (x - 0.5) / 0.5
        return x, grade, image_id


class ManifestImageDataset(Dataset):
    """Real X-ray images listed in Member 1 frozen split manifest."""

    def __init__(self, rows, image_root, image_size=224, augment=False):
        self.rows = rows
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image, ImageEnhance

        row = self.rows[index]
        path = Path(row["image_path"])
        if not path.is_absolute():
            path = self.image_root / path

        image = Image.open(path).convert("L")
        image = image.resize((self.image_size, self.image_size))

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            angle = random.uniform(-7, 7)
            image = image.rotate(angle, fillcolor=0)
            brightness = random.uniform(0.9, 1.1)
            image = ImageEnhance.Brightness(image).enhance(brightness)

        array = np.asarray(image, dtype=np.float32) / 255.0
        x = torch.from_numpy(array).unsqueeze(0)
        x = (x - 0.5) / 0.5
        return x, int(row["grade"]), str(row["image_id"])


def load_manifest(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    required = {"image_id", "image_path", "grade", "split"}
    if not rows or not required.issubset(rows[0].keys()):
        raise ValueError(f"Manifest must contain columns: {sorted(required)}")
    return {
        split: [row for row in rows if row["split"].strip().lower() == split]
        for split in ("train", "val", "test")
    }


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """3-block CNN. Last conv features are kept for Grad-CAM/embeddings."""

    def __init__(self, dropout=0.40):
        super().__init__()
        self.block1 = ConvBlock(1, 32)
        self.block2 = ConvBlock(32, 64)
        self.block3 = ConvBlock(64, 128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward_features(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return x

    def forward(self, x):
        features = self.forward_features(x)
        pooled = self.pool(features)
        return self.classifier(pooled)


def labels_from_dataset(dataset):
    if isinstance(dataset, PracticeImageDataset):
        return np.array([grade for _, grade, _ in dataset.samples])
    return np.array([int(row["grade"]) for row in dataset.rows])


def class_weights(labels, device):
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (NUM_CLASSES * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0.0, 0
    all_ids, all_true, all_pred, all_probs = [], [], [], []

    with torch.no_grad():
        for X_batch, y_batch, image_ids in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            probs = torch.softmax(logits, dim=1)

            total_loss += loss.item() * len(y_batch)
            total += len(y_batch)
            all_ids.extend(list(image_ids))
            all_true.extend(y_batch.cpu().numpy().tolist())
            all_pred.extend(torch.argmax(probs, dim=1).cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    y_true, y_pred = np.array(all_true), np.array(all_pred)
    recalls = []
    for grade in range(NUM_CLASSES):
        mask = y_true == grade
        recalls.append(float(np.mean(y_pred[mask] == grade)) if mask.any() else 0.0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": float(np.mean(y_true == y_pred)),
        "balanced_accuracy": float(np.mean(recalls)),
        "recalls": recalls,
        "image_ids": all_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": np.array(all_probs),
    }


def save_predictions(path, result, dataset_name):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "y_true", "y_pred", "prob_0", "prob_1",
                         "prob_2", "prob_3", "prob_4", "dataset"])
        for image_id, y_true, y_pred, probs in zip(
            result["image_ids"], result["y_true"],
            result["y_pred"], result["probs"]
        ):
            writer.writerow(
                [image_id, int(y_true), int(y_pred)]
                + [f"{float(p):.6f}" for p in probs]
                + [dataset_name]
            )
    print(f"Predictions saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=".")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-predictions", type=str, default=None)
    parser.add_argument("--save-checkpoint", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CS446 Member 3 Gate 3 - Custom CNN")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.manifest:
        image_size = args.image_size or 224
        splits = load_manifest(args.manifest)
        train_ds = ManifestImageDataset(
            splits["train"], args.image_root, image_size, augment=True)
        val_ds = ManifestImageDataset(
            splits["val"], args.image_root, image_size, augment=False)
        test_ds = ManifestImageDataset(
            splits["test"], args.image_root, image_size, augment=False)
        dataset_name = "k3_test"
        print(f"Loaded manifest: {args.manifest}")
    else:
        image_size = args.image_size or 64
        train_ds = PracticeImageDataset("train", 100, image_size)
        val_ds = PracticeImageDataset("val", 30, image_size)
        test_ds = PracticeImageDataset("test", 30, image_size)
        dataset_name = "practice"
        print("Using synthetic practice images. This is NOT a knee result.")

    print(f"Image size: {image_size}x{image_size}")
    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples:   {len(val_ds)}")
    print(f"Test samples:  {len(test_ds)}")

    train_labels = labels_from_dataset(train_ds)
    print("Train class counts: " +
          str(np.bincount(train_labels, minlength=NUM_CLASSES).tolist()))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    model = CustomCNN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_labels, device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4)

    best_val_loss, best_state = float("inf"), None
    bad_epochs, patience = 0, 8
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        for X_batch, y_batch, _ in train_loader:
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
    parameters = sum(p.numel() for p in model.parameters())

    print("\nGate 3 result")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Test loss: {test['loss']:.4f}")
    print(f"Test accuracy: {test['accuracy']:.4f}")
    print(f"Test balanced accuracy: {test['balanced_accuracy']:.4f}")
    print("Per-grade recall: " + ", ".join(
        f"KL{g}={test['recalls'][g]:.4f}" for g in range(NUM_CLASSES)))
    print(f"Parameters: {parameters:,}")
    print(f"Training time seconds: {time.time() - start:.2f}")

    if args.save_predictions:
        save_predictions(args.save_predictions, test, dataset_name)

    if args.save_checkpoint:
        checkpoint_path = Path(args.save_checkpoint)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "image_size": image_size,
            "num_classes": NUM_CLASSES,
            "best_val_loss": best_val_loss,
        }, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")

    print("\nGate 3 success means the 3-block CNN trained, validation")
    print("selected the best model, and test metrics were reported.")


if __name__ == "__main__":
    main()