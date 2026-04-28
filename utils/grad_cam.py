"""
utils/grad_cam.py
Grad-CAM visualization to interpret model predictions.
Highlights which regions of the leaf image influenced the model's decision.
"""

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image


def get_grad_cam(model: tf.keras.Model, img_array: np.ndarray,
                 layer_name: str = "conv5_block3_out") -> np.ndarray:
    """
    Compute Grad-CAM heatmap for a single image.

    Args:
        model      : Trained Keras model.
        img_array  : Preprocessed image array, shape (1, H, W, 3).
        layer_name : Target convolutional layer (last conv layer of ResNet-50 by default).

    Returns:
        heatmap    : np.ndarray of shape (H', W') with values in [0, 1].
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(heatmap: np.ndarray, original_img: np.ndarray,
                    alpha: float = 0.4) -> np.ndarray:
    """Superimpose coloured heatmap onto the original image."""
    heatmap_resized = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_resized]

    img_h, img_w = original_img.shape[:2]
    from PIL import Image as PILImage
    jet_heatmap = PILImage.fromarray(np.uint8(jet_heatmap * 255))
    jet_heatmap = jet_heatmap.resize((img_w, img_h))
    jet_heatmap = np.array(jet_heatmap) / 255.0

    superimposed = jet_heatmap * alpha + original_img / 255.0 * (1 - alpha)
    superimposed = np.clip(superimposed, 0, 1)
    return superimposed


def visualize_grad_cam(model, image_path: str, layer_name: str = "conv5_block3_out",
                       save_path: str = "results/grad_cam.png"):
    """End-to-end Grad-CAM pipeline for a single image."""
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    img_array = np.array(img)
    img_preprocessed = np.expand_dims(img_array / 255.0, axis=0)

    heatmap = get_grad_cam(model, img_preprocessed, layer_name)
    overlaid = overlay_heatmap(heatmap, img_array)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_array);        axes[0].set_title("Original Image");    axes[0].axis("off")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM Heatmap"); axes[1].axis("off")
    axes[2].imshow(overlaid);         axes[2].set_title("Overlay");           axes[2].axis("off")

    plt.suptitle("Grad-CAM Disease Localisation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Grad-CAM] Saved → {save_path}")
