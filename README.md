# 🎭 ISTVT: Interpretable Spatial-Temporal Video Transformer for Deepfake Detection

> EE656 Course Project | AI, Machine Learning & Deep Learning Applications  
> Indian Institute of Technology Kanpur

## 📌 Overview

This project presents a reproduction and analysis of the **Interpretable Spatial-Temporal Video Transformer (ISTVT)** proposed for **deepfake video detection**. The model leverages spatial-temporal attention mechanisms to detect manipulated videos while providing explainable predictions using **Layer-wise Relevance Propagation (LRP)**.

The project is trained and evaluated on the **Celeb-DF v2** dataset and demonstrates strong performance while remaining computationally efficient enough to run on a consumer GPU.

---

## 🚀 Key Features

- 🎥 Deepfake detection using Spatial-Temporal Vision Transformer
- 🧠 Interpretable AI using Layer-wise Relevance Propagation (LRP)
- 📊 Trained and evaluated on Celeb-DF v2 dataset
- ⚡ Lightweight implementation suitable for a 4 GB GPU
- 📈 Achieved **86.68% Validation Accuracy**
- 🔍 Generates spatial and temporal attention heatmaps
- 📹 Supports prediction on unseen videos

---

## 🏗️ Project Structure

```
├── dataset.py                 # Dataset loader
├── preprocess_videos.py       # Video preprocessing pipeline
├── model.py                   # ISTVT architecture
├── train.py                   # Model training
├── visualize.py               # LRP visualization & inference
├── ISTVT Report.pdf           # Project report
├── ISTVT ppt.pdf              # Project presentation
└── README.md
```

---

## 🧠 Model Architecture

The proposed model consists of:

- Frame Extraction
- Face Detection & Preprocessing
- Spatial Transformer Encoder
- Temporal Self-Attention
- Self-Subtract Module
- Classification Head
- Layer-wise Relevance Propagation (LRP)

---

## 📂 Dataset

**Dataset:** Celeb-DF v2

The dataset contains over **6,500 high-quality real and deepfake videos**, making it one of the most challenging benchmarks for deepfake detection.

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/ISTVT-Deepfake-Detection.git

cd ISTVT-Deepfake-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Preprocess Videos

```bash
python preprocess_videos.py
```

### Train the Model

```bash
python train.py
```

### Run Prediction & Visualization

```bash
python visualize.py
```

---

## 📈 Results

| Metric | Value |
|---------|-------|
| Dataset | Celeb-DF v2 |
| Best Validation Accuracy | **86.68%** |
| Prediction Confidence | **94.17% (Fake)** |
| Explainability | Layer-wise Relevance Propagation |

---

## 📊 Visualization

The model generates:

- Spatial Attention Heatmaps
- Temporal Attention Heatmaps
- Frame-wise Explainability using LRP

These visualizations help identify manipulated facial regions and temporal inconsistencies within videos.

---

## 💡 Applications

- Deepfake Detection
- Digital Media Forensics
- Fake News Detection
- Identity Verification
- Social Media Content Moderation
- Cybersecurity

---

## 🛠 Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Matplotlib
- Transformers
- Layer-wise Relevance Propagation (LRP)

---

## 📖 References

- Zhao et al., **Interpretable Spatial-Temporal Video Transformer (ISTVT)**, IEEE Transactions on Information Forensics and Security (TIFS), 2023.
- Celeb-DF v2 Dataset

---

## 👥 Team

- **Chitrank Singh Shekhawat**
- Arjit Agrawal
- Aarav Chauhan
- Rohan Singh
- Vansh Sejpal

Department of Computer Science & Engineering  
**Indian Institute of Technology Kanpur**

---

## 📜 License

This project is developed for academic and research purposes as part of the EE656 course at IIT Kanpur.

---

⭐ If you found this project useful, consider giving the repository a **Star**.
