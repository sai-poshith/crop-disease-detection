"""
data/dataset_loader.py
Loads and preprocesses the PlantVillage dataset for training.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ─── Constants ────────────────────────────────────────────────────────────────

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 38

TRAIN_SPLIT = 0.70
VAL_SPLIT   = 0.15
TEST_SPLIT  = 0.15


# ─── Data Generators ──────────────────────────────────────────────────────────

def get_data_generators(data_dir: str, batch_size: int = BATCH_SIZE):
    """
    Build train / validation / test generators with augmentation on train set.

    Args:
        data_dir  : Root directory containing one sub-folder per disease class.
        batch_size: Mini-batch size.

    Returns:
        train_gen, val_gen, test_gen, class_names
    """

    # ── Augmentation for training ──────────────────────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
        validation_split=VAL_SPLIT + TEST_SPLIT,   # reserve 30 % for val+test
    )

    # ── No augmentation for val / test ─────────────────────────────────────
    val_test_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VAL_SPLIT + TEST_SPLIT,
    )

    # ── Generators ─────────────────────────────────────────────────────────
    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = val_test_datagen.flow_from_directory(
        data_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    class_names = list(train_gen.class_indices.keys())
    print(f"[Dataset] Classes found : {len(class_names)}")
    print(f"[Dataset] Training samples  : {train_gen.samples}")
    print(f"[Dataset] Validation samples: {val_gen.samples}")

    return train_gen, val_gen, class_names


def get_test_generator(data_dir: str, batch_size: int = BATCH_SIZE):
    """Separate generator for the held-out test split."""
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)
    test_gen = test_datagen.flow_from_directory(
        data_dir,
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )
    print(f"[Dataset] Test samples: {test_gen.samples}")
    return test_gen
