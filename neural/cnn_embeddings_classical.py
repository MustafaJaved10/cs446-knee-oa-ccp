"""
CS446 Member 3 Gate 5: CNN embeddings + classical classifiers (M-9).

WHAT:
    CNN converts each X-ray into a feature vector (embedding).
    Then SVM, KNN and softmax classify those embeddings.

WHY:
    Sir requires M-9 deep features + classical. It also tests whether
    CNN features are strong enough that a simpler classifier can match
    or beat the CNN classifier head.

PRACTICE MODE:
    Trains the Gate 3 custom CNN briefly on synthetic images, extracts
    128-number embeddings, then trains SVM/KNN/softmax.
        python neural/cnn_embeddings_classical.py --epochs 8

REAL MODE LATER:
    Load best custom CNN or ResNet-18 checkpoint trained on frozen K3:
        python neural/cnn_embeddings_classical.py \
            --architecture resnet18 --checkpoint resnet18_best.pt \
            --manifest split_manifest.csv --image-root /content/knee_data \
            --save-dir evaluation/predictions

IMPORTANT:
    Scaling is fitted on train embeddings only. Test/K4 never tune models.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from custom_cnn import (
    CustomCNN,
    NUM_CLASSES,
    ManifestImageDataset,
    PracticeImageDataset,
    class_weights,
    labels_from_dataset,
    load_manifest,
    set_seed,
)
from resnet18_finetune import ResNet18KL


def extract_embeddings(model, loader, architecture, device):
    model.eval()
    all_embeddings, all_labels, all_ids = [], [], []
    with torch.no_grad():
        for X_batch, y_batch, image_ids in loader:
            X_batch = X_batch.to(device)
            if architecture == "custom":
                feature_maps = model.forward_features(X_batch)
                embeddings = torch.flatten(
                    nn.functional.adaptive_avg_pool2d(feature_maps, 1), 1)
            else:
                x = X_batch.repeat(1, 3, 1, 1) if X_batch.shape[1] == 1 else X_batch
                backbone = model.backbone
                x = backbone.conv1(x)
                x = backbone.bn1(x)
                x = backbone.relu(x)
                x = backbone.maxpool(x)
                x = backbone.layer1(x)
                x = backbone.layer2(x)
                x = backbone.layer3(x)
                x = backbone.layer4(x)
                x = backbone.avgpool(x)
                embeddings = torch.flatten(x, 1)
            all_embeddings.append(embeddings.cpu().numpy())
            all_labels.append(y_batch.numpy())
            all_ids.extend(list(image_ids))
    return (np.concatenate(all_embeddings), np.concatenate(all_labels), all_ids)


def metrics(y_true, y_pred):
    accuracy = float(np.mean(y_true == y_pred))
    recalls = []
    for grade in range(NUM_CLASSES):
        mask = y_true == grade
        recalls.append(float(np.mean(y_pred[mask] == grade)) if mask.any() else 0.0)
    return accuracy, float(np.mean(recalls)), recalls


def save_prediction_csv(path, image_ids, y_true, y_pred, probabilities, dataset):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "y_true", "y_pred", "prob_0", "prob_1",
                         "prob_2", "prob_3", "prob_4", "dataset"])
        for image_id, true, pred, probs in zip(
                image_ids, y_true, y_pred, probabilities):
            writer.writerow([image_id, int(true), int(pred)] +
                            [f"{p:.6f}" for p in probs] + [dataset])
    print(f"Predictions saved: {path}")


def train_practice_cnn(train_loader, val_loader, train_labels, epochs, device):
    """Brief practice training so embeddings contain class information."""
    model = CustomCNN().to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_labels, device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(1, epochs + 1):
        model.train()
        for X_batch, y_batch, _ in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        print(f"Practice CNN epoch {epoch}/{epochs} done")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=["custom", "resnet18"],
                        default="custom")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--manifest", type=str, default=None)
    parser.add_argument("--image-root", type=str, default=".")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=8,
                        help="Practice CNN epochs only")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-dir", type=str, default=None)
    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("CS446 Member 3 Gate 5 - CNN embeddings + classical (M-9)")
    print(f"Device: {device}")
    print(f"Architecture: {args.architecture}")

    if args.manifest:
        image_size = args.image_size or 224
        splits = load_manifest(args.manifest)
        train_ds = ManifestImageDataset(
            splits["train"], args.image_root, image_size, augment=False)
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

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    train_labels = labels_from_dataset(train_ds)

    start = time.time()
    if args.checkpoint:
        model = (CustomCNN() if args.architecture == "custom"
                 else ResNet18KL(pretrained=False)).to(device)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        print(f"Checkpoint loaded: {args.checkpoint}")
    elif args.manifest:
        raise ValueError("Real manifest mode needs --checkpoint")
    else:
        if args.architecture != "custom":
            raise ValueError("Practice mode uses custom CNN; ResNet needs checkpoint")
        model = train_practice_cnn(
            train_loader, val_loader, train_labels, args.epochs, device)

    # Embedding extraction must not shuffle, so IDs stay aligned.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size)
    X_train, y_train, _ = extract_embeddings(
        model, train_loader, args.architecture, device)
    X_val, y_val, _ = extract_embeddings(
        model, val_loader, args.architecture, device)
    X_test, y_test, test_ids = extract_embeddings(
        model, test_loader, args.architecture, device)

    print(f"Train embeddings: {X_train.shape}")
    print(f"Val embeddings:   {X_val.shape}")
    print(f"Test embeddings:  {X_test.shape}")

    classifiers = {
        "svm": make_pipeline(
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", probability=True,
                class_weight="balanced", random_state=42)),
        "knn": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)),
        "softmax": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000,
                               class_weight="balanced", random_state=42)),
    }

    print("\nGate 5 results")
    for name, classifier in classifiers.items():
        classifier.fit(X_train, y_train)
        val_pred = classifier.predict(X_val)
        test_pred = classifier.predict(X_test)
        probabilities = classifier.predict_proba(X_test)

        # Align probability columns to KL0..KL4 even if a class is absent.
        aligned = np.zeros((len(y_test), NUM_CLASSES))
        for column, grade in enumerate(classifier.classes_):
            aligned[:, int(grade)] = probabilities[:, column]

        val_acc, val_bal, _ = metrics(y_val, val_pred)
        test_acc, test_bal, recalls = metrics(y_test, test_pred)
        print(f"{name.upper()}: val_acc={val_acc:.4f}, "
              f"val_balanced={val_bal:.4f}, test_acc={test_acc:.4f}, "
              f"test_balanced={test_bal:.4f}")
        print("  Per-grade recall: " + ", ".join(
            f"KL{g}={recalls[g]:.4f}" for g in range(NUM_CLASSES)))

        if args.save_dir:
            save_prediction_csv(
                Path(args.save_dir) / f"embeddings_{name}_test.csv",
                test_ids, y_test, test_pred, aligned, dataset_name)

    print(f"Total time seconds: {time.time() - start:.2f}")
    print("\nGate 5 success means CNN embeddings were extracted and")
    print("SVM, KNN and softmax were trained/evaluated honestly.")


if __name__ == "__main__":
    main()