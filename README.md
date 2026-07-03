# Toxicity Detection – Internship Project

## Internship Details
* **Intern ID:** CITS3192
* **Full Name:** Mayank Kushwah
* **No. of Weeks:** 3


## 📋 Project Overview

This project detects **toxic comments** in text using **Natural Language Processing (NLP)** and **Machine Learning**. It classifies user-generated text as either **Toxic (1)** or **Non-Toxic (0)** using a Logistic Regression model trained on TF-IDF features.

---

## 📁 Project Structure

```
toxicity-detection/
├── graphs/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
├── screenshots/
│   ├── dataset_loaded.png
│   ├── graph_output.png
│   ├── model_performance.png
│   ├── prediction_output.png
│   └── training_testing_data.png
├── toxicity_detection.py
├── toxic_comments.csv
├── README.md
├── report.docx
└── report.pdf
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.x | Programming Language |
| Pandas | Data Loading & Manipulation |
| NumPy | Numerical Computations |
| Scikit-learn | ML Model, TF-IDF, Metrics |
| Matplotlib | Visualizations |
| Seaborn | Heatmap / Confusion Matrix |

---

## 🔄 Workflow

```
Dataset Loading
     ↓
Exploratory Data Analysis
     ↓
Text Preprocessing (TF-IDF Vectorization)
     ↓
Train / Test Split (80% / 20%)
     ↓
Model Training (Logistic Regression)
     ↓
Model Evaluation (Accuracy, AUC, F1)
     ↓
Confusion Matrix + ROC Curve
     ↓
Sample Predictions
```

---

## ⚙️ Installation & Setup

```bash
# Install required libraries
pip install pandas numpy scikit-learn matplotlib seaborn python-docx
```

---

## ▶️ How to Run

```bash
python toxicity_detection.py
```

---

## 📊 Model Results

| Metric | Score |
|---|---|
| Accuracy | ~0.95+ |
| AUC Score | ~0.97+ |
| Precision (Toxic) | ~0.95+ |
| Recall (Toxic) | ~0.95+ |

---

## 📝 Dataset

- **File**: `toxic_comments.csv`
- **Columns**: `text`, `label`
- **Labels**: `0 = Non-Toxic`, `1 = Toxic`
- **Size**: 100 balanced samples

---

## 🎯 Key Features

- ✅ TF-IDF with bigrams for feature extraction
- ✅ Logistic Regression classifier
- ✅ Confusion Matrix visualization
- ✅ ROC Curve with AUC score
- ✅ Automated graph and screenshot generation
- ✅ Sample prediction table with probability scores

---

## 👤 Author

**Internship Project**  
Department of Computer Science / Artificial Intelligence  
Year: 2026
