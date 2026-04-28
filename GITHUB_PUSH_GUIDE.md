# 🚀 GitHub Push Guide — Step by Step

Follow these steps to push your project to GitHub.

---

## Step 1: Create a GitHub Repository

1. Go to https://github.com
2. Click **"New"** (green button) → Create a new repository
3. Repository name: `crop-disease-detection`
4. Description: `Crop Disease Detection using Deep Learning (ResNet50, VGG16, InceptionV3)`
5. Set to **Public**
6. **DO NOT** check "Initialize with README" (we have our own)
7. Click **Create repository**

---

## Step 2: Initialize Git in Your Project Folder

Open terminal inside your project folder and run:

```bash
cd crop-disease-detection

git init
git add .
git commit -m "🌿 Initial commit: Crop Disease Detection using Deep Learning"
```

---

## Step 3: Connect to GitHub & Push

```bash
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/crop-disease-detection.git
git push -u origin main
```

> Replace `YOUR_USERNAME` with your actual GitHub username.

---

## Step 4: Verify on GitHub

- Visit `https://github.com/YOUR_USERNAME/crop-disease-detection`
- You should see all your files and the README rendered beautifully ✅

---

## Optional: Add GitHub Topics (Tags)

On your GitHub repo page → Click ⚙️ (gear icon near "About") → Add topics:
```
deep-learning, plant-disease, cnn, resnet50, transfer-learning, tensorflow, agriculture, python
```

---

## Optional: Add a Demo GIF or Screenshot

Put a result image in `results/` folder and reference it in README:
```markdown
![Demo](results/model_comparison.png)
```

Then commit and push again:
```bash
git add results/
git commit -m "Add result visualizations"
git push
```
