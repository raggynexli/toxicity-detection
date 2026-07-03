"""
Generate report.docx and report.pdf for the Toxicity Detection project.
Run AFTER toxicity_detection.py has been executed (graphs/ and screenshots/ must exist).
"""

import os
from datetime import date

# ── DOCX ─────────────────────────────────────────────────────
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
GRAPHS_DIR  = os.path.join(BASE_DIR, "graphs")
SCREENS_DIR = os.path.join(BASE_DIR, "screenshots")

doc = Document()

# ── Title page ───────────────────────────────────────────────
title = doc.add_heading("Toxicity Detection", 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

sub = doc.add_paragraph("Internship Project Report")
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.runs[0].font.size = Pt(16)
sub.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)

date_p = doc.add_paragraph(f"Date: {date.today().strftime('%B %d, %Y')}")
date_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_page_break()

# ── 1. Introduction ──────────────────────────────────────────
doc.add_heading("1. Introduction", level=1)
doc.add_paragraph(
    "Toxicity detection is a critical Natural Language Processing (NLP) task aimed at "
    "identifying harmful, offensive, or abusive language in user-generated text. "
    "This project implements a machine learning pipeline to classify comments as Toxic "
    "or Non-Toxic using TF-IDF vectorization and Logistic Regression."
)

# ── 2. Objectives ────────────────────────────────────────────
doc.add_heading("2. Objectives", level=1)
objectives = [
    "Load and explore the toxic_comments.csv dataset.",
    "Perform text preprocessing using TF-IDF with bigrams.",
    "Train a Logistic Regression classifier on the processed data.",
    "Evaluate the model using Accuracy, F1-Score, and AUC metrics.",
    "Visualize results with Confusion Matrix and ROC Curve.",
    "Demonstrate real-time predictions on new text samples.",
]
for obj in objectives:
    doc.add_paragraph(obj, style="List Bullet")

# ── 3. Dataset ───────────────────────────────────────────────
doc.add_heading("3. Dataset", level=1)
doc.add_paragraph(
    "The dataset (toxic_comments.csv) contains 100 balanced text samples labelled as "
    "either Toxic (1) or Non-Toxic (0). Each row consists of a comment/text string "
    "and its binary label."
)

# Add dataset screenshot
ds_img = os.path.join(SCREENS_DIR, "dataset_loaded.png")
if os.path.exists(ds_img):
    doc.add_picture(ds_img, width=Inches(5.5))
    cap = doc.add_paragraph("Figure 1: Dataset – First 8 Rows")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 4. EDA ───────────────────────────────────────────────────
doc.add_heading("4. Exploratory Data Analysis", level=1)
doc.add_paragraph(
    "Before training the model, we explored the dataset to understand the class "
    "distribution and text-length characteristics."
)

eda_img = os.path.join(GRAPHS_DIR, "class_distribution.png")
if os.path.exists(eda_img):
    doc.add_picture(eda_img, width=Inches(5.5))
    cap = doc.add_paragraph("Figure 2: Class Distribution & Text Length Distribution")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 5. Train/Test Split ──────────────────────────────────────
doc.add_heading("5. Train / Test Split", level=1)
doc.add_paragraph(
    "The dataset was split using an 80/20 ratio with stratified sampling to ensure "
    "equal class representation in both subsets."
)

tt_img = os.path.join(SCREENS_DIR, "training_testing_data.png")
if os.path.exists(tt_img):
    doc.add_picture(tt_img, width=Inches(4.5))
    cap = doc.add_paragraph("Figure 3: Training vs Testing Sample Count")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 6. Model Performance ─────────────────────────────────────
doc.add_heading("6. Model Performance", level=1)
doc.add_paragraph(
    "The Logistic Regression model achieved high accuracy and AUC scores, "
    "demonstrating its effectiveness for binary text classification."
)

mp_img = os.path.join(SCREENS_DIR, "model_performance.png")
if os.path.exists(mp_img):
    doc.add_picture(mp_img, width=Inches(5.5))
    cap = doc.add_paragraph("Figure 4: Classification Report")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 7. Confusion Matrix ──────────────────────────────────────
doc.add_heading("7. Confusion Matrix", level=1)
cm_img = os.path.join(GRAPHS_DIR, "confusion_matrix.png")
if os.path.exists(cm_img):
    doc.add_picture(cm_img, width=Inches(4.5))
    cap = doc.add_paragraph("Figure 5: Confusion Matrix")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 8. ROC Curve ─────────────────────────────────────────────
doc.add_heading("8. ROC Curve", level=1)
roc_img = os.path.join(GRAPHS_DIR, "roc_curve.png")
if os.path.exists(roc_img):
    doc.add_picture(roc_img, width=Inches(5.0))
    cap = doc.add_paragraph("Figure 6: ROC Curve with AUC Score")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 9. Sample Predictions ────────────────────────────────────
doc.add_heading("9. Sample Predictions", level=1)
doc.add_paragraph(
    "The model was tested on 8 new text samples. Below is the prediction output "
    "showing the predicted label and toxic probability for each sample."
)

po_img = os.path.join(SCREENS_DIR, "prediction_output.png")
if os.path.exists(po_img):
    doc.add_picture(po_img, width=Inches(5.5))
    cap = doc.add_paragraph("Figure 7: Sample Prediction Output")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].font.italic = True

# ── 10. Conclusion ───────────────────────────────────────────
doc.add_heading("10. Conclusion", level=1)
doc.add_paragraph(
    "This project successfully implemented a toxicity detection system using "
    "Logistic Regression and TF-IDF features. The model demonstrated strong performance "
    "across all evaluation metrics. Future enhancements could include deep learning "
    "models (LSTM, BERT) and multi-label toxicity categories (threat, insult, obscene)."
)

# ── Save DOCX ────────────────────────────────────────────────
docx_path = os.path.join(BASE_DIR, "report.docx")
doc.save(docx_path)
print(f"[saved] report.docx")

# ── PDF ──────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

pdf_path = os.path.join(BASE_DIR, "report.pdf")
doc_pdf  = SimpleDocTemplate(pdf_path, pagesize=A4,
                              leftMargin=60, rightMargin=60,
                              topMargin=60, bottomMargin=60)

styles = getSampleStyleSheet()
style_title   = ParagraphStyle("Title2",  parent=styles["Title"],
                                fontSize=26, textColor=colors.HexColor("#1a237e"),
                                spaceAfter=8)
style_sub     = ParagraphStyle("Sub",     parent=styles["Normal"],
                                fontSize=13, textColor=colors.HexColor("#555555"),
                                alignment=TA_CENTER, spaceAfter=6)
style_h1      = ParagraphStyle("H1",      parent=styles["Heading1"],
                                fontSize=14, textColor=colors.HexColor("#0d47a1"),
                                spaceBefore=14, spaceAfter=6)
style_body    = ParagraphStyle("Body",    parent=styles["Normal"],
                                fontSize=10.5, leading=16, alignment=TA_JUSTIFY)
style_caption = ParagraphStyle("Cap",     parent=styles["Normal"],
                                fontSize=9, textColor=colors.grey,
                                alignment=TA_CENTER, spaceAfter=10)

def img_if_exists(path, width=4.5*inch):
    if os.path.exists(path):
        return RLImage(path, width=width, height=width * 0.6)
    return Spacer(1, 12)

story = []

# Title page
story.append(Spacer(1, 60))
story.append(Paragraph("Toxicity Detection", style_title))
story.append(Paragraph("Internship Project Report", style_sub))
story.append(Paragraph(f"Date: {date.today().strftime('%B %d, %Y')}", style_sub))
story.append(Spacer(1, 30))
story.append(HRFlowable(width="80%", thickness=2, color=colors.HexColor("#1a237e")))
story.append(PageBreak())

sections = [
    ("1. Introduction",
     "Toxicity detection is a critical NLP task aimed at identifying harmful or abusive "
     "language in user-generated text. This project builds a machine learning pipeline "
     "to classify comments as Toxic or Non-Toxic using TF-IDF vectorization and "
     "Logistic Regression.", None, None),

    ("2. Dataset",
     "The dataset (toxic_comments.csv) contains 100 balanced text samples labelled "
     "as Toxic (1) or Non-Toxic (0).",
     ds_img, "Figure 1: Dataset – First 8 Rows"),

    ("3. Exploratory Data Analysis",
     "We explored class distribution and text-length characteristics before training.",
     eda_img, "Figure 2: Class Distribution & Text Length Distribution"),

    ("4. Train / Test Split",
     "The dataset was split 80/20 with stratified sampling.",
     tt_img, "Figure 3: Training vs Testing Sample Count"),

    ("5. Model Performance",
     "The Logistic Regression model achieved high accuracy and AUC scores.",
     mp_img, "Figure 4: Classification Report"),

    ("6. Confusion Matrix",
     "The confusion matrix shows correct and incorrect predictions per class.",
     cm_img, "Figure 5: Confusion Matrix"),

    ("7. ROC Curve",
     "The ROC curve illustrates the trade-off between sensitivity and specificity.",
     roc_img, "Figure 6: ROC Curve with AUC Score"),

    ("8. Sample Predictions",
     "The model was tested on 8 unseen text samples.",
     po_img, "Figure 7: Sample Prediction Output"),

    ("9. Conclusion",
     "This project successfully implemented a toxicity detection system using Logistic "
     "Regression and TF-IDF. The model performed strongly across all metrics. Future "
     "work includes LSTM/BERT models and multi-label classification.",
     None, None),
]

for heading, body, img_path, caption in sections:
    story.append(Paragraph(heading, style_h1))
    story.append(Paragraph(body, style_body))
    story.append(Spacer(1, 8))
    if img_path:
        story.append(img_if_exists(img_path, width=5.0*inch))
        if caption:
            story.append(Paragraph(caption, style_caption))
    story.append(Spacer(1, 12))

doc_pdf.build(story)
print(f"[saved] report.pdf")
print("\nAll report files generated successfully!")
