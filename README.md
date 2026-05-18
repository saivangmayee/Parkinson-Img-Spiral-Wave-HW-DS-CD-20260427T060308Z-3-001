# 🧠 Parkinson's Disease Detection using Spiral & Wave Handwriting Images

A hierarchical deep learning system that detects **Parkinson's Disease (PD)** from hand-drawn **spiral** and **wave** images using transfer learning with **ResNet-18**, **Vision Transformer (ViT-B/16)**, and a custom **HybridNeuroFusion** model that combines both architectures.

---

## 📌 Table of Contents

- [Abstract](#abstract)
- [Project Modules](#project-modules)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Models & Architecture](#models--architecture)
- [Results](#results)
- [Algorithm](#algorithm)
- [Software Requirements](#software-requirements)
- [Usage](#usage)
- [Contributing](#contributing)
- [License](#license)

---

## 📖 Abstract

Parkinson's Disease is a neurological disorder that affects motor functions, especially handwriting, making early detection essential. Traditional diagnosis methods are often subjective and time-consuming. This project proposes a **Hierarchical Deep Learning** approach using handwriting images — spiral and wave patterns — to detect Parkinson's Disease. The system uses convolutional neural networks to extract multi-level features and classify inputs into *Parkinson* or *Healthy* categories. The proposed **HybridNeuroFusion** model achieves up to **86.67% accuracy**, demonstrating strong performance as an effective, non-invasive, and cost-efficient solution for early Parkinson's Disease detection.

---

## 🧩 Project Modules

| Module | Description |
|--------|-------------|
| **Module 1: Data Collection** | Handwriting images (spiral and wave patterns) sourced from the Kaggle Parkinson's Dataset, covering both Parkinson and healthy individuals |
| **Module 2: Image Preprocessing** | Resizing to 224×224, grayscale conversion to 3-channel, normalization to `[0.5, 0.5, 0.5]` mean and std for pretrained model compatibility |
| **Module 3: Feature Extraction** | CNN-based automatic extraction of edges, curves, and handwriting patterns using ResNet-18 (512-d) and ViT-B/16 (768-d) |
| **Module 4: Hierarchical Learning** | Multi-level deep learning to capture both low-level (CNN) and high-level (Transformer attention) features simultaneously |
| **Module 5: Classification** | Fully connected layers with ReLU activation and Dropout(0.3) classifying fused features (1280-d) into Parkinson or Healthy |

---

## 📂 Dataset

The dataset consists of hand-drawn spiral and wave images from both healthy individuals and Parkinson's Disease patients.

**Dataset Source:** [Kaggle — Parkinson's Drawings](https://www.kaggle.com/datasets/kmader/parkinsonsdrawings)

```
Dataset/
├── spiral/
│   ├── training/
│   │   ├── healthy/
│   │   └── parkinson/
│   └── testing/
│       ├── healthy/
│       └── parkinson/
└── wave/
    ├── training/
    │   ├── healthy/
    │   └── parkinson/
    └── testing/
        ├── healthy/
        └── parkinson/
```

**Classes:** `['healthy', 'parkinson']`

> ⚠️ Download the dataset from Kaggle and place it under `../Dataset/` relative to the notebook directory.

---

## 🗂️ Project Structure

```
Parkinson-Img-Spiral-Wave/
│
├── Dataset/                        # Dataset root (spiral + wave)
│
├── notebooks/
│   └── Parkinson_Detection.ipynb   # Main training & evaluation notebook
│
├── resnet18_pd.pth                 # Saved ResNet-18 model weights
├── vit_pd.pth                      # Saved ViT-B/16 model weights
├── hybrid_pd.pth                   # Saved HybridNeuroFusion model weights
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended; CPU is also supported)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/saivangmayee/Parkinson-Img-Spiral-Wave-HW-DS-CD-20260427T060308Z-3-001.git
cd Parkinson-Img-Spiral-Wave-HW-DS-CD-20260427T060308Z-3-001

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
torch
torchvision
scikit-learn
numpy
matplotlib
seaborn
Pillow
jupyter
```

---

## 🏗️ Models & Architecture

### Image Preprocessing Pipeline

```python
transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),   # Grayscale → 3-channel for pretrained models
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])
```

---

### Model 1 — ResNet-18 (Fine-tuned)

A lightweight CNN pretrained on ImageNet with its final fully connected layer replaced for binary classification.

```
ResNet-18  →  fc replaced: Linear(512 → 2)
Optimizer  :  Adam (lr = 0.001)
Loss       :  CrossEntropyLoss
Batch Size :  32
Epochs     :  5
```

---

### Model 2 — Vision Transformer ViT-B/16 (Fine-tuned)

A transformer-based model using 12 encoder blocks with multi-head self-attention, pretrained on ImageNet-21k.

```
ViT-B/16   →  heads.head replaced: Linear(768 → 2)
Optimizer  :  Adam (lr = 0.0001)
Loss       :  CrossEntropyLoss
Batch Size :  32
Epochs     :  5
```

---

### Model 3 — HybridNeuroFusion (Custom)

A novel hybrid architecture that fuses local CNN spatial features with global transformer attention features for richer representation.

```python
class HybridNeuroFusion(nn.Module):
    # ResNet-18 (feature extractor)  →  512-d
    # ViT-B/16  (feature extractor)  →  768-d
    # Concatenated                   → 1280-d
    # FC: Linear(1280→256) → ReLU → Dropout(0.3) → Linear(256→2)

Optimizer  :  Adam (lr = 0.0001)
Loss       :  CrossEntropyLoss
Batch Size :  16
Epochs     :  5
```

**Architecture Diagram:**

```
     Input Image (224×224)
            │
     ┌──────┴──────┐
     │             │
 ResNet-18      ViT-B/16
  (512-d)        (768-d)
     └──────┬──────┘
            │ Concatenate → 1280-d
      Linear(1280 → 256)
            │ ReLU
       Dropout(0.3)
      Linear(256 → 2)
            │
       Softmax Output
   ┌────────┴────────┐
 Healthy         Parkinson
```

---

## 📊 Results

### Test Metrics Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **ResNet-18** | 81.67% | 77.14% | 90.00% | 83.08% |
| **ViT-B/16** | 81.67% | 91.30% | 70.00% | 79.25% |
| **HybridNeuroFusion** ⭐ | **86.67%** | **95.83%** | **76.67%** | **85.19%** |

### Confusion Matrices

**ResNet-18**
```
                  Predicted
                Healthy  Parkinson
Actual Healthy    22         8
       Parkinson   3        27
```

**ViT-B/16**
```
                  Predicted
                Healthy  Parkinson
Actual Healthy    28         2
       Parkinson   9        21
```

**HybridNeuroFusion**
```
                  Predicted
                Healthy  Parkinson
Actual Healthy    29         1
       Parkinson   7        23
```

> 💡 **Key Insight:** HybridNeuroFusion achieves the best overall accuracy (86.67%) and the highest precision (95.83%), meaning it is the most reliable model at avoiding false positives — a critical requirement in medical diagnosis.

---

## 🔁 Algorithm

```
1.  Start
2.  Load Dataset      — Spiral and wave handwriting images from Kaggle
3.  Preprocess        — Resize (224×224), normalize, convert grayscale → 3-channel
4.  Split Dataset     — Training / Testing partitions via ImageFolder
5.  Initialize Model  — ResNet-18 / ViT-B/16 / HybridNeuroFusion
6.  Feature Extraction— CNN: local spatial features | ViT: global attention features
7.  Hierarchical Fusion (HybridNeuroFusion only) — Concatenate 512-d + 768-d → 1280-d
8.  Train Model       — Adam optimizer, CrossEntropyLoss, 5 epochs
9.  Save Model        — Store weights as .pth checkpoint
10. Evaluate          — Accuracy, Precision, Recall, F1-Score, Confusion Matrix
11. Predict           — Classify new input image as Healthy or Parkinson
12. Display Output    — Print and visualize prediction result
13. Stop
```

---

## 💻 Software Requirements

| Component | Details |
|-----------|---------|
| **Operating System** | Windows / Linux / macOS |
| **Programming Language** | Python 3.8+ |
| **Development Environment** | Jupyter Notebook / Google Colab / VS Code |
| **Deep Learning Framework** | PyTorch, TorchVision |
| **ML Library** | Scikit-learn |
| **Data & Visualization** | NumPy, Pandas, Matplotlib, Seaborn |
| **Image Processing** | Pillow (PIL), OpenCV |
| **Dataset Source** | Kaggle Parkinson's Handwriting Dataset |
| **GPU Acceleration** | CUDA (optional but strongly recommended) |

---

## 🚀 Usage

### Run the Notebook

```bash
jupyter notebook notebooks/Parkinson_Detection.ipynb
```

### Train a Model

Set `can_train = True` inside the notebook before running to retrain from scratch. Trained weights will be saved as `.pth` files automatically.

### Load a Saved Model and Evaluate

```python
# Example: Load HybridNeuroFusion
loaded_model = HybridNeuroFusion().to(device)
loaded_model.load_state_dict(torch.load("hybrid_pd.pth", map_location=device))
loaded_model.eval()
```

### Predict on a Single Image

```python
from PIL import Image
import torchvision.transforms as transforms
import torch

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

img = Image.open("path/to/image.png")
input_tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = loaded_model(input_tensor)
    _, pred = torch.max(output, 1)

class_names = ['healthy', 'parkinson']
print("Prediction:", class_names[pred.item()])
```

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add feature"`
4. Push: `git push origin feature/your-feature`
5. Open a Pull Request

Please follow PEP 8 coding style and include descriptive comments in your code.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Sai Vangmayee**  
GitHub: [@saivangmayee](https://github.com/saivangmayee)

---

> 💡 *Non-invasive early detection of Parkinson's Disease through handwriting analysis — bridging AI and healthcare for better patient outcomes.*
