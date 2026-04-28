"""
models/inceptionv3_model.py
InceptionV3 transfer-learning model for crop disease detection.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


def build_inceptionv3(num_classes: int = 38, learning_rate: float = 1e-4) -> Model:
    """
    Build a fine-tuned InceptionV3 classifier.

    InceptionV3 uses parallel convolution paths (inception modules) to
    capture multi-scale features efficiently (96.2% on PlantVillage).

    Args:
        num_classes   : Number of disease categories.
        learning_rate : Adam learning rate.

    Returns:
        Compiled Keras Model.
    """

    base = InceptionV3(
        include_top=False,
        weights="imagenet",
        input_shape=(299, 299, 3),   # InceptionV3 expects 299×299
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(299, 299, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs, name="InceptionV3_CropDisease")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(model.summary())
    return model


def get_callbacks(checkpoint_path: str = "results/inceptionv3_best.h5"):
    return [
        ModelCheckpoint(checkpoint_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]
