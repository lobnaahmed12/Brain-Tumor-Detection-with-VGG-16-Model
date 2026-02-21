
---

# Brain Tumor Detection with VGG-16

## Overview

This project implements a **brain tumor detection system** using **MRI scans**. It uses a **pretrained VGG16 convolutional neural network** with fine-tuning to classify MRI images into two categories:

* **No tumor** (`no`)
* **Tumor** (`yes`)

The model achieves high accuracy by leveraging pretrained ImageNet features and adding a custom classifier head suitable for medical image classification.

---

## Dataset

* **Source:** [Kaggle – Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
* **Folder Structure:**

```
brain_tumor_dataset/
    train/
        no/
        yes/
    val/
        no/
        yes/
```

* **Number of classes:** 2
* **Preprocessing / Augmentation:**

  * Resize images to 224×224 pixels
  * Random horizontal flip and rotation for training
  * Normalize using ImageNet mean and standard deviation

---

## Model Architecture

* **Base Model:** Pretrained VGG16

* **Layer Freezing:**

  * Frozen: First 4 convolutional blocks (`features[:24]`)
  * Trainable: Last convolutional block (`features[24:]`)

* **Custom Classifier:**

```
Linear(25088 → 512) → ReLU → BatchNorm → Dropout(0.5)
Linear(512 → 128) → ReLU → Dropout(0.3)
Linear(128 → 2) → Output logits
```

* **Loss Function:** CrossEntropyLoss
* **Optimizer:** Adam (learning rate = 1e-4)
* **Learning Rate Scheduler:** StepLR (step size = 5, gamma = 0.5)

---

## Training

* **Device:** CPU (or GPU if available)
* **Epochs:** 7
* **Batch size:** 32

### Training Results

| Epoch | Train Loss | Validation Accuracy |
| ----- | ---------- | ------------------- |
| 1     | 0.5485     | 87.35%              |
| 2     | 0.3566     | 91.70%              |
| 3     | 0.2588     | 96.84%              |
| 4     | 0.1961     | 96.44%              |
| 5     | 0.1581     | 98.02%              |
| 6     | 0.1293     | 98.02%              |
| 7     | 0.1033     | 98.81%              |

The model converges quickly and demonstrates high accuracy on MRI scans.

---

## Usage

1. **Clone the repository** or download the Python script.
2. **Prepare the dataset** using the structure above.
3. **Install dependencies:**

```bash
pip install torch torchvision matplotlib
```

4. **Run the training script:**

```bash
python brain_tumor_vgg16.py
```


---

## Notes

* Reduce batch size if training on CPU (e.g., 16 or 8) to avoid memory issues.
* You can fine-tune more convolutional layers after initial training for better domain adaptation.
* Data augmentation improves model generalization on MRI images.

---

## References

1. K. Simonyan & A. Zisserman, *“Very Deep Convolutional Networks for Large-Scale Image Recognition”*, 2014 (VGG16).
2. [Kaggle Dataset: Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)

---

If you want, I can also **add a “Code Usage Example” section showing how to predict on a single MRI image**, so the README is even more complete.

Do you want me to add that?
