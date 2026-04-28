"""
train.py
Main training script for crop disease detection.

Usage:
    python train.py --model resnet50 --data_dir data/plantvillage --epochs 30
    python train.py --model vgg16    --data_dir data/plantvillage --epochs 30
    python train.py --model inception --data_dir data/plantvillage --epochs 30
"""

import argparse
import os
import tensorflow as tf
from data.dataset_loader import get_data_generators, NUM_CLASSES
from utils.plot_results import plot_training_history

# ─── Argument Parser ──────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="Train crop disease detection model")
parser.add_argument("--model",      type=str, default="resnet50",
                    choices=["resnet50", "vgg16", "inception"],
                    help="Model architecture to train")
parser.add_argument("--data_dir",   type=str, default="data/plantvillage",
                    help="Path to PlantVillage dataset directory")
parser.add_argument("--epochs",     type=int, default=30,
                    help="Number of training epochs")
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--lr",         type=float, default=1e-4,
                    help="Initial learning rate")
parser.add_argument("--fine_tune",  action="store_true",
                    help="Enable Phase-2 fine-tuning after initial training")
args = parser.parse_args()

# ─── GPU Configuration ────────────────────────────────────────────────────────

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"[GPU] {len(gpus)} GPU(s) detected.")
else:
    print("[GPU] No GPU found — training on CPU.")

os.makedirs("results", exist_ok=True)

# ─── Data ─────────────────────────────────────────────────────────────────────

train_gen, val_gen, class_names = get_data_generators(
    args.data_dir, batch_size=args.batch_size
)

# ─── Model ────────────────────────────────────────────────────────────────────

if args.model == "resnet50":
    from models.resnet50_model import build_resnet50, get_callbacks, unfreeze_top_layers
    model = build_resnet50(num_classes=NUM_CLASSES, learning_rate=args.lr)
    callbacks = get_callbacks("results/resnet50_best.h5")

elif args.model == "vgg16":
    from models.vgg16_model import build_vgg16, get_callbacks
    model = build_vgg16(num_classes=NUM_CLASSES, learning_rate=args.lr)
    callbacks = get_callbacks("results/vgg16_best.h5")

else:  # inception
    from models.inceptionv3_model import build_inceptionv3, get_callbacks
    model = build_inceptionv3(num_classes=NUM_CLASSES, learning_rate=args.lr)
    callbacks = get_callbacks("results/inceptionv3_best.h5")

# ─── Phase 1: Train top layers ────────────────────────────────────────────────

print(f"\n{'='*60}")
print(f" Phase 1: Training custom head — {args.model.upper()}")
print(f"{'='*60}\n")

history = model.fit(
    train_gen,
    epochs=args.epochs,
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=1,
)

plot_training_history(history, save_path=f"results/{args.model}_phase1.png")

# ─── Phase 2: Fine-tuning (optional) ─────────────────────────────────────────

if args.fine_tune and args.model == "resnet50":
    print(f"\n{'='*60}")
    print(" Phase 2: Fine-tuning last 30 ResNet-50 layers")
    print(f"{'='*60}\n")

    model = unfreeze_top_layers(model, num_layers=30, learning_rate=1e-5)
    history_ft = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )
    plot_training_history(history_ft, save_path=f"results/{args.model}_phase2.png")

print(f"\n[Done] Model saved → results/{args.model}_best.h5")
