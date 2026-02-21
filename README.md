Brain Tumor Detection with VGG-16

Project Overview

This project implements a brain tumor detection system using MRI scans. It leverages a pretrained VGG16 CNN with fine-tuning to classify brain MRI images into:

No tumor (no)

Tumor (yes)

The model achieves high accuracy by combining pretrained ImageNet features with a custom classifier for MRI-specific patterns.

<p align="center"> <img src="https://i.imgur.com/YOUR_IMAGE_HERE.png" alt="Brain MRI Example" width="500"/> </p>
Dataset

Source: Kaggle – Brain MRI Images for Brain Tumor Detection

Folder Structure:

brain_tumor_dataset/
    train/
        no/
        yes/
    val/
        no/
        yes/

Number of classes: 2

Preprocessing / Augmentation:

Resize to 224×224 pixels

Random horizontal flips & rotations

Normalize with ImageNet mean & std

Model Architecture

Base Model: Pretrained VGG16

Layer Freezing:

Frozen: First 4 convolutional blocks (features[:24]) → generic features

Trainable: Last convolutional block (features[24:]) → MRI-specific patterns

Custom Classifier:

Linear(25088 → 512) → ReLU → BatchNorm → Dropout(0.5)
Linear(512 → 128) → ReLU → Dropout(0.3)
Linear(128 → 2) → Output

Loss: CrossEntropyLoss

Optimizer: Adam (lr=1e-4)

Scheduler: StepLR (step_size=5, gamma=0.5)

Training Results

Device: GPU (if available) / CPU

Epochs: 7

Batch size: 32

Epoch	Train Loss	Validation Accuracy
1	0.5485	87.35%
2	0.3566	91.70%
3	0.2588	96.84%
4	0.1961	96.44%
5	0.1581	98.02%
6	0.1293	98.02%
7	0.1033	98.81%
<p align="center"> <img src="https://i.imgur.com/YOUR_TRAINING_PLOT.png" alt="Training Loss & Accuracy" width="600"/> </p>

The model converges quickly and achieves high accuracy on MRI scans.

⚡ How to Run

Clone the repository or download the notebook.

Prepare the dataset with the structure above.

Install dependencies:

pip install torch torchvision matplotlib

Run the training script:

python brain_tumor_vgg16.py

Save trained model (optional):

torch.save(model.state_dict(), "vgg16_brain_tumor.pth")
Notes

Reduce batch size to 16 or 8 if training on CPU.

You can fine-tune more convolutional layers for better domain adaptation after initial training.

Use torchvision.transforms for data augmentation to improve generalization.

Example Predictions
<p align="center"> <img src="https://i.imgur.com/YOUR_PREDICTION_EXAMPLE.png" alt="Example Predictions" width="500"/> </p>

Blue = Predicted No Tumor

Red = Predicted Tumor

References

K. Simonyan & A. Zisserman, “Very Deep Convolutional Networks for Large-Scale Image Recognition”, 2014 (VGG16).

Kaggle Dataset: Brain MRI Images for Brain Tumor Detection
