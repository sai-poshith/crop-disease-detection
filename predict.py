"""
predict.py
Single-image inference for crop disease detection.

Usage:
    python predict.py --image leaf.jpg --model resnet50 \
                      --weights results/resnet50_best.h5
"""

import argparse
import numpy as np
import tensorflow as tf
from PIL import Image
import json, os

# ─── Class names (PlantVillage 38 classes) ────────────────────────────────────

CLASS_NAMES = [
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust",
    "Apple___healthy", "Blueberry___healthy", "Cherry___Powdery_mildew",
    "Cherry___healthy", "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust", "Corn___Northern_Leaf_Blight", "Corn___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy",
    "Squash___Powdery_mildew", "Strawberry___Leaf_scorch",
    "Strawberry___healthy", "Tomato___Bacterial_spot",
    "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot", "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
]

# ─── Args ─────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--image",   type=str, required=True, help="Path to leaf image")
parser.add_argument("--model",   type=str, default="resnet50",
                    choices=["resnet50", "vgg16", "inception"])
parser.add_argument("--weights", type=str, required=True, help="Path to .h5 weights")
parser.add_argument("--top_k",   type=int, default=5, help="Show top-K predictions")
args = parser.parse_args()

# ─── Load model ───────────────────────────────────────────────────────────────

model = tf.keras.models.load_model(args.weights)
img_size = (299, 299) if args.model == "inception" else (224, 224)

# ─── Preprocess image ─────────────────────────────────────────────────────────

img = Image.open(args.image).convert("RGB").resize(img_size)
arr = np.array(img) / 255.0
arr = np.expand_dims(arr, axis=0)   # shape: (1, H, W, 3)

# ─── Predict ──────────────────────────────────────────────────────────────────

probs = model.predict(arr)[0]
top_k_idx = probs.argsort()[::-1][:args.top_k]

print(f"\n[Predict] Image : {args.image}")
print(f"[Predict] Model : {args.model.upper()}\n")
print(f"{'Rank':<6} {'Class':<50} {'Confidence':>12}")
print("-" * 70)
for rank, idx in enumerate(top_k_idx, 1):
    print(f"  {rank:<4} {CLASS_NAMES[idx]:<50} {probs[idx]*100:>10.2f}%")

top_class = CLASS_NAMES[top_k_idx[0]]
top_conf  = probs[top_k_idx[0]] * 100
print(f"\n✅  Predicted Disease : {top_class}  ({top_conf:.2f}% confidence)\n")
