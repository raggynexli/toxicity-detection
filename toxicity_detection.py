# ============================================================
#  Toxicity Detection - Internship Project
#  Author  : [Your Name]
#  Date    : 2026
#  Dataset : toxic_comments.csv
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc
)

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
GRAPHS_DIR    = os.path.join(BASE_DIR, "graphs")
SCREENS_DIR   = os.path.join(BASE_DIR, "screenshots")
DATASET_PATH  = os.path.join(BASE_DIR, "toxic_comments.csv")

os.makedirs(GRAPHS_DIR,  exist_ok=True)
os.makedirs(SCREENS_DIR, exist_ok=True)

# ── Helper: save figure ──────────────────────────────────────
def save_fig(path, dpi=150):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()
    print(f"  [saved] {os.path.relpath(path, BASE_DIR)}")

# ════════════════════════════════════════════════════════════
# STEP 1 – Load Dataset
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 1: Loading Dataset")
print("="*60)

df = pd.read_csv(DATASET_PATH)
print(df.head(10).to_string())
print(f"\nShape : {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"Missing values:\n{df.isnull().sum()}")

# ── Screenshot 1 : dataset_loaded ───────────────────────────
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis("off")
tbl = ax.table(
    cellText  = df.head(8).values,
    colLabels = df.columns,
    cellLoc   = "center",
    loc       = "center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1.2, 1.6)
plt.title("Dataset Loaded – First 8 Rows", fontsize=13, fontweight="bold", pad=14)
save_fig(os.path.join(SCREENS_DIR, "dataset_loaded.png"))

# ════════════════════════════════════════════════════════════
# STEP 2 – Exploratory Data Analysis
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 2: Exploratory Data Analysis")
print("="*60)

label_counts = df["label"].value_counts()
print(f"\nClass Distribution:\n{label_counts.to_string()}")

# Bar chart – class distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ["#4CAF50", "#F44336"]
axes[0].bar(["Non-Toxic (0)", "Toxic (1)"],
            label_counts.values,
            color=colors, edgecolor="black", width=0.5)
axes[0].set_title("Class Distribution", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Class", fontsize=11)
axes[0].set_ylabel("Count",  fontsize=11)
for i, v in enumerate(label_counts.values):
    axes[0].text(i, v + 20, str(v), ha="center", fontweight="bold", fontsize=11)

# Text-length distribution
df["text_length"] = df["text"].str.len()
axes[1].hist(df[df["label"]==0]["text_length"], bins=40,
             alpha=0.7, color="#4CAF50", label="Non-Toxic")
axes[1].hist(df[df["label"]==1]["text_length"], bins=40,
             alpha=0.7, color="#F44336", label="Toxic")
axes[1].set_title("Text Length Distribution", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Character Count", fontsize=11)
axes[1].set_ylabel("Frequency",       fontsize=11)
axes[1].legend()

save_fig(os.path.join(GRAPHS_DIR, "class_distribution.png"))

# ── Screenshot 2 : graph_output ─────────────────────────────
import shutil
shutil.copy(
    os.path.join(GRAPHS_DIR, "class_distribution.png"),
    os.path.join(SCREENS_DIR, "graph_output.png")
)
print("  [saved] screenshots/graph_output.png")

# ════════════════════════════════════════════════════════════
# STEP 3 – Preprocessing & Feature Extraction
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 3: Preprocessing & TF-IDF Vectorization")
print("="*60)

X = df["text"].fillna("")
y = df["label"]

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
X_tfidf = vectorizer.fit_transform(X)
print(f"TF-IDF Matrix Shape: {X_tfidf.shape}")

# ════════════════════════════════════════════════════════════
# STEP 4 – Train / Test Split
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 4: Train / Test Split")
print("="*60)

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}")

# ── Screenshot 3 : training_testing_data ────────────────────
labels_split = ["Training Set", "Testing Set"]
sizes_split  = [X_train.shape[0], X_test.shape[0]]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(labels_split, sizes_split,
              color=["#2196F3", "#FF9800"], edgecolor="black", width=0.45)
ax.set_title("Train / Test Split", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Samples", fontsize=12)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 15,
            str(int(bar.get_height())),
            ha="center", fontweight="bold", fontsize=12)
save_fig(os.path.join(SCREENS_DIR, "training_testing_data.png"))

# ════════════════════════════════════════════════════════════
# STEP 5 – Model Training
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 5: Training Logistic Regression Model")
print("="*60)

model = LogisticRegression(max_iter=500, C=1.0, random_state=42)
model.fit(X_train, y_train)
print("  Model training complete.")

# ════════════════════════════════════════════════════════════
# STEP 6 – Evaluation
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 6: Model Evaluation")
print("="*60)

y_pred   = model.predict(X_test)
y_proba  = model.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy : {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Non-Toxic", "Toxic"]))

# ── Screenshot 4 : model_performance ────────────────────────
report_dict = classification_report(
    y_test, y_pred,
    target_names=["Non-Toxic", "Toxic"],
    output_dict=True
)
report_df = pd.DataFrame(report_dict).transpose().round(4)

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.axis("off")
tbl = ax.table(
    cellText  = report_df.values,
    colLabels = report_df.columns,
    rowLabels = report_df.index,
    cellLoc   = "center",
    loc       = "center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.3, 1.8)
plt.title(f"Model Performance Report  (Accuracy = {accuracy:.4f})",
          fontsize=13, fontweight="bold", pad=14)
save_fig(os.path.join(SCREENS_DIR, "model_performance.png"))

# ════════════════════════════════════════════════════════════
# STEP 7 – Confusion Matrix
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 7: Confusion Matrix")
print("="*60)

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Non-Toxic", "Toxic"],
            yticklabels=["Non-Toxic", "Toxic"],
            linewidths=0.5, ax=ax)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
save_fig(os.path.join(GRAPHS_DIR, "confusion_matrix.png"))

# ════════════════════════════════════════════════════════════
# STEP 8 – ROC Curve
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 8: ROC Curve")
print("="*60)

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc     = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color="#E91E63", lw=2,
        label=f"ROC Curve (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.12, color="#E91E63")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate",  fontsize=12)
ax.set_title("ROC Curve – Toxicity Detection", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=11)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
save_fig(os.path.join(GRAPHS_DIR, "roc_curve.png"))

print(f"\n  AUC Score : {roc_auc:.4f}")

# ════════════════════════════════════════════════════════════
# STEP 9 – Prediction Output Sample
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  STEP 9: Sample Predictions")
print("="*60)

sample_texts = [
    "You are absolutely wonderful and kind!",
    "I hate you so much, go away!",
    "The weather is nice today.",
    "You're a complete idiot and nobody likes you.",
    "Thank you for your help, I appreciate it.",
    "This is the worst thing I've ever seen.",
    "Have a great day everyone!",
    "Shut up you moron, nobody asked you.",
]

sample_vec   = vectorizer.transform(sample_texts)
sample_pred  = model.predict(sample_vec)
sample_proba = model.predict_proba(sample_vec)[:, 1]

results_df = pd.DataFrame({
    "Text"             : sample_texts,
    "Predicted Label"  : ["Toxic" if p==1 else "Non-Toxic" for p in sample_pred],
    "Toxic Probability": [f"{p:.4f}" for p in sample_proba],
})
print(results_df.to_string(index=False))

# ── Screenshot 5 : prediction_output ────────────────────────
fig, ax = plt.subplots(figsize=(13, 4))
ax.axis("off")
tbl = ax.table(
    cellText  = results_df.values,
    colLabels = results_df.columns,
    cellLoc   = "center",
    loc       = "center"
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.8)

# colour rows by label
for i, label in enumerate(["Toxic" if p==1 else "Non-Toxic" for p in sample_pred]):
    colour = "#FFEBEE" if label == "Toxic" else "#E8F5E9"
    for j in range(len(results_df.columns)):
        tbl[i+1, j].set_facecolor(colour)

plt.title("Sample Prediction Output", fontsize=13, fontweight="bold", pad=14)
save_fig(os.path.join(SCREENS_DIR, "prediction_output.png"))

# ════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  PROJECT SUMMARY")
print("="*60)
print(f"  Dataset shape      : {df.shape}")
print(f"  Training samples   : {X_train.shape[0]}")
print(f"  Testing  samples   : {X_test.shape[0]}")
print(f"  Model Accuracy     : {accuracy:.4f}")
print(f"  AUC Score          : {roc_auc:.4f}")
print(f"\n  Graphs saved in    : graphs/")
print(f"  Screenshots saved  : screenshots/")
print("="*60)
print("\n  Toxicity Detection – Complete!\n")
