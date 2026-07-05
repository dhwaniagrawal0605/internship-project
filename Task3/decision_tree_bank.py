"""
Task-03 (Prodigy InfoTech Data Science Internship)
Build a Decision Tree Classifier to predict whether a bank customer will
subscribe to a term deposit (target: y = yes/no) using the UCI Bank
Marketing dataset.

Dataset: bank-full.csv (45,211 rows, 17 columns, semicolon-separated)

Steps:
  1. Load & preprocess (encode categorical features)
  2. Train/test split (80/20, stratified)
  3. Find optimal max_depth via cross-validation
  4. Train final DecisionTreeClassifier
  5. Evaluate: accuracy, classification report, confusion matrix, ROC-AUC

Outputs (written next to this script):
  dt_depth_vs_accuracy.png   -- test accuracy vs tree depth
  dt_confusion_matrix.png    -- confusion matrix heatmap
  dt_feature_importance.png  -- top feature importances
  dt_roc_curve.png           -- ROC curve with AUC score
  dt_tree_visualization.png  -- decision tree (depth 4)

Run:
    python3 decision_tree_bank.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, roc_auc_score, ConfusionMatrixDisplay
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
candidate_paths = [
    os.path.join(SCRIPT_DIR, "bank-full.csv"),
    os.path.join(SCRIPT_DIR, "bank+marketing", "bank", "bank-full.csv"),
    os.path.join(SCRIPT_DIR, "bank+marketing", "bank", "bank.csv"),
]

DATA_PATH = next((p for p in candidate_paths if os.path.exists(p)), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "Bank marketing dataset not found. Expected bank-full.csv in the task folder or under 'bank+marketing/bank'."
    )

# ── 1. LOAD & PREPROCESS ────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, sep=";")
print(f"Shape: {df.shape}")
print(f"Class distribution:\n{df['y'].value_counts()}\n")

# Encode all categorical (object) columns with LabelEncoder
le_dict = {}
df_enc = df.copy()
for col in df_enc.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    le_dict[col] = le

X = df_enc.drop(columns=["y"])
y = df_enc["y"]   # 0 = no, 1 = yes

# ── 2. TRAIN / TEST SPLIT ───────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# ── 3. FIND OPTIMAL DEPTH ───────────────────────────────────────────────────
depths = range(1, 21)
cv_scores = []
test_scores = []
for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    cv  = cross_val_score(clf, X_train, y_train, cv=5, scoring="accuracy").mean()
    clf.fit(X_train, y_train)
    ts  = clf.score(X_test, y_test)
    cv_scores.append(cv)
    test_scores.append(ts)

best_depth = depths[int(np.argmax(cv_scores))]
print(f"Best depth (CV): {best_depth}  |  CV accuracy: {max(cv_scores):.4f}")

# Chart 1 -- depth vs accuracy
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(list(depths), cv_scores,   marker="o", label="CV accuracy (train)",  color="#3b4cca")
ax.plot(list(depths), test_scores, marker="s", label="Test accuracy",         color="#e8743b")
ax.axvline(best_depth, color="grey", linestyle="--", alpha=0.7,
           label=f"Best depth = {best_depth}")
ax.set_title("Decision Tree: Accuracy vs Max Depth")
ax.set_xlabel("Max Depth")
ax.set_ylabel("Accuracy")
ax.legend()
ax.set_xticks(list(depths))
ax.grid(alpha=0.3)
fig.tight_layout()
p1 = os.path.join(SCRIPT_DIR, "dt_depth_vs_accuracy.png")
fig.savefig(p1, dpi=150)
plt.close(fig)
print("Saved:", p1)

# ── 4. TRAIN FINAL MODEL ────────────────────────────────────────────────────
clf_final = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
clf_final.fit(X_train, y_train)
y_pred  = clf_final.predict(X_test)
y_proba = clf_final.predict_proba(X_test)[:, 1]

acc = clf_final.score(X_test, y_test)
auc = roc_auc_score(y_test, y_proba)
print(f"\nFinal model -- Test Accuracy: {acc:.4f}  |  ROC-AUC: {auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred,
      target_names=le_dict["y"].classes_))

# Chart 2 -- confusion matrix
fig, ax = plt.subplots(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=le_dict["y"].classes_)
disp.plot(ax=ax, colorbar=True, cmap="Blues")
ax.set_title(f"Confusion Matrix (Test set, accuracy={acc:.2%})")
fig.tight_layout()
p2 = os.path.join(SCRIPT_DIR, "dt_confusion_matrix.png")
fig.savefig(p2, dpi=150)
plt.close(fig)
print("Saved:", p2)

# Chart 3 -- feature importance
importances = pd.Series(clf_final.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=True)
top = importances.tail(15)

fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.barh(top.index, top.values, color="#3b4cca")
ax.set_title("Top Feature Importances (Decision Tree)")
ax.set_xlabel("Importance")
for b, v in zip(bars, top.values):
    ax.text(b.get_width() + 0.002, b.get_y() + b.get_height()/2,
            f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(0, top.values.max() * 1.2)
fig.tight_layout()
p3 = os.path.join(SCRIPT_DIR, "dt_feature_importance.png")
fig.savefig(p3, dpi=150)
plt.close(fig)
print("Saved:", p3)

# Chart 4 -- ROC curve
fpr, tpr, _ = roc_curve(y_test, y_proba)
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color="#3b4cca", lw=2, label=f"Decision Tree (AUC = {auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve -- Bank Marketing Decision Tree")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)
fig.tight_layout()
p4 = os.path.join(SCRIPT_DIR, "dt_roc_curve.png")
fig.savefig(p4, dpi=150)
plt.close(fig)
print("Saved:", p4)

# Chart 5 -- tree visualization (capped at depth 4 for readability)
viz_clf = DecisionTreeClassifier(max_depth=4, random_state=42)
viz_clf.fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(
    viz_clf,
    feature_names=list(X.columns),
    class_names=list(le_dict["y"].classes_),
    filled=True,
    rounded=True,
    fontsize=8,
    ax=ax,
    max_depth=4,
    impurity=False,
    proportion=True,
)
ax.set_title("Decision Tree Visualization (depth=4, for readability)", fontsize=13)
fig.tight_layout()
p5 = os.path.join(SCRIPT_DIR, "dt_tree_visualization.png")
fig.savefig(p5, dpi=120, bbox_inches="tight")
plt.close(fig)
print("Saved:", p5)

print("\nAll outputs generated successfully.")
print(f"Summary -> Accuracy: {acc:.2%}  |  ROC-AUC: {auc:.4f}  |  Best depth: {best_depth}")
