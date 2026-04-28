"""
utils/plot_results.py
Training history visualization and result plots.
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history, save_path: str = "results/training_history.png"):
    """Plot accuracy and loss curves side-by-side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    ax1.plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss
    ax2.plot(history.history["loss"],     label="Train Loss", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Training history saved → {save_path}")


def plot_model_comparison(results: dict, save_path: str = "results/model_comparison.png"):
    """
    Bar chart comparing multiple models.

    Args:
        results : { "ResNet-50": {"accuracy": 97.8, "precision": 97.5, ...}, ... }
    """
    models  = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    colors  = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    x = np.arange(len(models))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(), color=color, alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f"{bar.get_height():.1f}%",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title("Model Performance Comparison on PlantVillage Dataset",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(90, 100)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] Model comparison saved → {save_path}")


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo_results = {
        "ResNet-50":   {"accuracy": 97.8, "precision": 97.5, "recall": 97.9, "f1_score": 97.7},
        "InceptionV3": {"accuracy": 96.2, "precision": 96.0, "recall": 96.4, "f1_score": 96.2},
        "VGG-16":      {"accuracy": 95.4, "precision": 95.1, "recall": 95.6, "f1_score": 95.3},
    }
    import os; os.makedirs("results", exist_ok=True)
    plot_model_comparison(demo_results)
    print("Demo comparison chart generated.")
