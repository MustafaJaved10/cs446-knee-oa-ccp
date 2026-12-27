"""Member 4 starter: calculate metrics from one predictions CSV.

Usage:
    python evaluate_predictions.py dummy_predictions.csv

What this file does:
    Reads y_true, y_pred and prob_0..prob_4, checks the format,
    then prints accuracy, balanced accuracy, F1-macro, MCC, QWK,
    per-grade recall and the confusion matrix.
    It uses only built-in Python, so no extra install is needed.

Why:
    Every model M-1 to M-9 must be checked with the same metric code,
    so the benchmark is fair.
"""
import csv
import math
import sys
from collections import Counter

REQUIRED = ["image_id", "y_true", "y_pred", "prob_0", "prob_1",
            "prob_2", "prob_3", "prob_4", "dataset"]
LABELS = [0, 1, 2, 3, 4]

def main(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Predictions file is empty.")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    y_true, y_pred = [], []
    for r in rows:
        probs = [float(r[f"prob_{i}"]) for i in LABELS]
        if not (0.98 < sum(probs) < 1.02):
            print(f"WARNING: probabilities for {r['image_id']} do not add up to about 1.0")
        y_true.append(int(r["y_true"]))
        y_pred.append(int(r["y_pred"]))

    n = len(rows)
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    cm = [[0] * 5 for _ in LABELS]
    for a, b in zip(y_true, y_pred):
        cm[a][b] += 1

    recalls, f1s = [], []
    for k in LABELS:
        tp = cm[k][k]
        fn = sum(cm[k]) - tp
        fp = sum(cm[i][k] for i in LABELS) - tp
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1s.append(f1)

    # Multiclass MCC
    t_counts, p_counts = Counter(y_true), Counter(y_pred)
    numerator = correct * n - sum(p_counts[k] * t_counts[k] for k in LABELS)
    denom = math.sqrt((n*n - sum(p_counts[k]**2 for k in LABELS)) *
                      (n*n - sum(t_counts[k]**2 for k in LABELS)))
    mcc = numerator / denom if denom else 0.0

    # Quadratic weighted kappa (QWK): nearby grade mistakes are punished less
    # than far mistakes, e.g. real 0 predicted 4 is much worse than real 0 predicted 1.
    observed = expected = 0.0
    for i in LABELS:
        for j in LABELS:
            w = ((i - j) ** 2) / 16.0
            observed += w * cm[i][j]
            expected += w * (t_counts[i] * p_counts[j] / n)
    qwk = 1 - observed / expected if expected else 0.0

    print(f"Rows checked: {n}")
    print(f"Accuracy: {correct / n:.4f}")
    print(f"Balanced accuracy: {sum(recalls) / 5:.4f}")
    print(f"F1-macro: {sum(f1s) / 5:.4f}")
    print(f"MCC: {mcc:.4f}")
    print(f"QWK: {qwk:.4f}")
    print("\nPer-grade recall:")
    for k in LABELS:
        print(f"  Grade {k}: {recalls[k]:.4f}")
    print("\nConfusion matrix (rows = real grade, columns = predicted grade):")
    for row in cm:
        print(row)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python evaluate_predictions.py dummy_predictions.csv")
        raise SystemExit(1)
    main(sys.argv[1])
