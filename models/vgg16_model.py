"""
models/vgg16_model.py
VGG-16 transfer-learning model for crop disease detection.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


def build_vgg16(num_classes: int = 38, learning_rate: float = 1e-4) -> Model:
    """
    Build a fine-tuned VGG-16 classifier.

    VGG-16 uses a uniform deep architecture with 3×3 convolutions.
    It serves as a strong baseline (95.4% on PlantVillage).

    Args:
        num_classes   : Number of disease categories.
        learning_rate : Adam learning rate.

    Returns:
        Compiled Keras Model.
    """

    base = VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = layers.Flatten()(x)
    x = layers.Dense(4096, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(4096, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="VGG16_CropDisease")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(model.summary())
    return model


def get_callbacks(checkpoint_path: str = "results/vgg16_best.h5"):
    return [
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]
