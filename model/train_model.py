"""
Trains a TF-IDF + Linear SVM intent classifier on the Zynxis FAQ dataset.
Saves the trained pipeline (with calibrated probabilities for confidence
thresholding) as model/intent_classifier.joblib, plus an evaluation report.
"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "zynxis_faq_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "intent_classifier.joblib")
REPORT_PATH = os.path.join(BASE_DIR, "evaluation_report.txt")
CM_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")


def main():
    df = pd.read_csv(DATA_PATH)
    X, y = df["text"], df["intent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3
        )),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"Test Accuracy: {acc:.4f}")
    print(f"Macro F1: {f1_macro:.4f}")
    print(report)

    with open(REPORT_PATH, "w") as f:
        f.write(f"Zynxis FAQ Intent Classifier - Evaluation Report\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Test Accuracy: {acc:.4f}\n")
        f.write(f"Macro F1 Score: {f1_macro:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(11, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False)
    plt.title("Zynxis FAQ Intent Classifier - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(CM_PATH, dpi=150)
    plt.close()

    # Retrain on full dataset for deployment (more data = better generalization)
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved deployment model to {MODEL_PATH}")
    print(f"Saved evaluation report to {REPORT_PATH}")
    print(f"Saved confusion matrix to {CM_PATH}")


if __name__ == "__main__":
    main()
