"""
Project 1 - Step 2b: Train & compare gesture classifiers
--------------------------------------------------------
  python step2_train.py

What you learn here:
  * Why a random split LIES for frame data (neighbouring frames are near
    duplicates) -> we split by SESSION instead (GroupShuffleSplit)
  * Comparing classic models: kNN, SVM, Random Forest, MLP
  * Reading a classification report + confusion matrix
  * Saving the best model for real-time use (Step 3)

Outputs (in models/):
  gesture_clf.joblib        best model + label names
  confusion_matrix.png      put this in your README / portfolio
"""

from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.base import clone
from sklearn.model_selection import (GroupShuffleSplit, LeaveOneGroupOut,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import FEATURE_SETS, build_features

HERE = Path(__file__).parent
DATA_FILE = HERE / "data" / "gestures.csv"
OUT_DIR = HERE / "models"


def load():
    df = pd.read_csv(DATA_FILE)
    feat_cols = [c for c in df.columns if c[0] in "xyz" and c[1:].isdigit()]
    X = df[feat_cols].to_numpy(np.float32)
    y = df["label"].to_numpy()
    groups = df["session"].to_numpy()
    print(f"{len(df)} samples, {len(np.unique(y))} classes, "
          f"{len(np.unique(groups))} sessions")
    print(df["label"].value_counts().to_string(), "\n")
    return X, y, groups


def split(X, y, groups):
    if len(np.unique(groups)) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
        tr, te = next(gss.split(X, y, groups))
        print("Split: by session (honest estimate)")
        missing = set(np.unique(y)) - set(np.unique(y[tr]))
        if missing:
            print("  WARNING: classes missing from train split:", missing)
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.3,
                                  stratify=y, random_state=42)
        print("Split: random (ONLY 1 session -> accuracy will look too good. "
              "Record a 2nd session!)")
    return X[tr], X[te], y[tr], y[te]


MODELS = {
    "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    # SVC(probability=True) is deprecated in new scikit-learn -> calibrate explicitly
    "SVM (RBF)": make_pipeline(StandardScaler(), CalibratedClassifierCV(
        SVC(C=10, gamma="scale"), method="sigmoid", cv=3, ensemble=False)),
    "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    "MLP": make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=600,
                                       early_stopping=True, random_state=42)),
}


def evaluate(model, X_tr, X_te, y_tr, y_te):
    t = time.perf_counter()
    model.fit(X_tr, y_tr)
    train_s = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(100):                          # single-sample latency, like live use
        model.predict_proba(X_te[:1])
    latency_ms = (time.perf_counter() - t) / 100 * 1000
    f1 = f1_score(y_te, model.predict(X_te), average="macro")
    return f1, train_s, latency_ms


def main():
    X63, y, groups = load()
    idx = np.arange(len(y))
    tr, te, _, _ = split(idx.reshape(-1, 1), y, groups)
    tr, te = tr.ravel(), te.ravel()

    results = []
    print(f"\n{'features':<9} {'model':<13} {'macro-F1':>8} {'train':>7} {'latency':>11}")
    for fs in FEATURE_SETS:
        X = build_features(X63, fs)
        for name, proto in MODELS.items():
            model = clone(proto)
            f1, train_s, lat = evaluate(model, X[tr], X[te], y[tr], y[te])
            if lat < 5:                     # only keep models fast enough for real time
                results.append((f1, fs, name, model))
            print(f"{fs:<9} {name:<13} {f1:>8.3f} {train_s:>6.1f}s {lat:>8.2f} ms")

    f1, fs, best_name, best = max(results, key=lambda r: r[0])
    X = build_features(X63, fs)
    print(f"\nBest: {best_name} on '{fs}' features (macro-F1 {f1:.3f})\n")
    print(classification_report(y[te], best.predict(X[te]), digits=3))

    if len(np.unique(groups)) >= 3:
        logo = cross_val_score(clone(MODELS[best_name]), X, y, groups=groups,
                               cv=LeaveOneGroupOut(), scoring="f1_macro", n_jobs=-1)
        print("Leave-one-session-out macro-F1:")
        for g, sc in zip(np.unique(groups), logo):
            flag = "   <-- weak, inspect this session" if sc < logo.mean() - 0.1 else ""
            print(f"  {g:<16} {sc:.3f}{flag}")
        print(f"  mean {logo.mean():.3f} +/- {logo.std():.3f}\n")

    OUT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_estimator(best, X[te], y[te], ax=ax, cmap="Blues",
                                          xticks_rotation=45, normalize="true",
                                          values_format=".2f")
    ax.set_title(f"Gesture classifier - {best_name} ({fs})")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)

    # Retrain the winner on ALL data before saving
    best.fit(X, y)
    joblib.dump({"model": best, "labels": list(best.classes_), "name": best_name,
                 "features": fs}, OUT_DIR / "gesture_clf.joblib")
    print("Saved models/gesture_clf.joblib and models/confusion_matrix.png")


if __name__ == "__main__":
    main()