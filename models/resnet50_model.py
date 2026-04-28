"""
models/resnet50_model.py
ResNet-50 transfer-learning model for crop disease detection.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)


def build_resnet50(num_classes: int = 38, learning_rate: float = 1e-4) -> Model:
    """
    Build a fine-tuned ResNet-50 classifier.

    Strategy
    --------
    1. Load ResNet-50 with ImageNet weights, exclude top FC layers.
    2. Freeze all base layers initially.
    3. Add a custom classification head.
    4. (Optional) Unfreeze the last N layers for fine-tuning.

    Args:
        num_classes   : Number of disease categories (38 for PlantVillage).
        learning_rate : Initial learning rate for Adam optimiser.

    Returns:
        Compiled Keras Model.
    """

    # ── Base model ──────────────────────────────────────────────────────────
    base = ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    base.trainable = False          # freeze for Phase-1 training

    # ── Custom head ─────────────────────────────────────────────────────────
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="ResNet50_CropDisease")

    # ── Compile ─────────────────────────────────────────────────────────────
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(model.summary())
    return model


def unfreeze_top_layers(model: Model, num_layers: int = 30,
                        learning_rate: float = 1e-5) -> Model:
    """
    Unfreeze the last `num_layers` of the ResNet-50 base for fine-tuning.

    Call this after Phase-1 training has converged.
    """
    base = model.layers[1]          # ResNet50 is the second layer
    base.trainable = True
    for layer in base.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(checkpoint_path: str = "results/resnet50_best.h5"):
    """Standard callbacks for training."""
    return [
        ModelCheckpoint(
            checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
