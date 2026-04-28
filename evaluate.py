"""
evaluate.py
Evaluate a trained model on the test set and produce a classification report.

Usage:
    python evaluate.py --model resnet50 --weights results/resnet50_best.h5 \
                       --data_dir data/plantvillage
"""

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)
from data.dataset_loader import get_test_generator

# ─── Args ─────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--model",    type=str, required=True,
                    choices=["resnet50", "vgg16", "inception"])
parser.add_argument("--weights",  type=str, required=True,
                    help="Path to .h5 weights file")
parser.add_argument("--data_dir", type=str, default="data/plantvillage")
parser.add_argument("--batch_size", type=int, default=32)
args = parser.parse_args()

# ─── Load model ───────────────────────────────────────────────────────────────

model = tf.keras.models.load_model(args.weights)
print(f"[Evaluate] Loaded: {args.weights}")

# ─── Test generator ───────────────────────────────────────────────────────────

test_gen = get_test_generator(args.data_dir, batch_size=args.batch_size)
class_names = list(test_gen.class_indices.keys())

# ─── Predictions ──────────────────────────────────────────────────────────────

print("[Evaluate] Running predictions …")
preds = model.predict(test_gen, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = test_gen.classes

# ─── Metrics ──────────────────────────────────────────────────────────────────

acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted")
rec  = recall_score(y_true, y_pred, average="weighted")
f1   = f1_score(y_true, y_pred, average="weighted")

print(f"\n{'='*50}")
print(f"  Model      : {args.model.upper()}")
print(f"  Accuracy   : {acc*100:.2f}%")
print(f"  Precision  : {prec*100:.2f}%")
print(f"  Recall     : {rec*100:.2f}%")
print(f"  F1-Score   : {f1*100:.2f}%")
print(f"{'='*50}\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# ─── Confusion Matrix ─────────────────────────────────────────────────────────

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(18, 16))
sns.heatmap(cm, annot=False, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title(f"Confusion Matrix — {args.model.upper()}", fontsize=16)
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
cm_path = f"results/{args.model}_confusion_matrix.png"
plt.savefig(cm_path, dpi=150)
print(f"[Evaluate] Confusion matrix saved → {cm_path}")
