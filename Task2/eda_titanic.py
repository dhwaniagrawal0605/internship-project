"""
Task-02 (Prodigy InfoTech Data Science Internship)
Perform data cleaning and exploratory data analysis (EDA) on the Titanic dataset.
Explore relationships between variables and identify patterns and trends.

Dataset: Kaggle Titanic -- train.csv (891 rows, 12 columns)

Outputs (written next to this script):
  eda_overview.png          -- missing value audit + survival counts
  eda_survival_analysis.png -- survival rates by Sex, Pclass, Embarked, Age group
  eda_distributions.png     -- Age & Fare distributions + correlation heatmap

Run:
    python3 eda_titanic.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

candidate_paths = [
    os.path.join(SCRIPT_DIR, "train.csv"),
    os.path.join(SCRIPT_DIR, "titanic (1)", "train.csv"),
    os.path.join(SCRIPT_DIR, "titanic", "train.csv"),
]

TRAIN_CSV = next((p for p in candidate_paths if os.path.exists(p)), None)
if TRAIN_CSV is None:
    raise FileNotFoundError(
        "Titanic training dataset not found. Expected train.csv in the task folder or in a nested 'titanic' folder."
    )

C_DIED     = "#e05c5c"
C_SURVIVED = "#4c9be8"

# ── 1. LOAD & CLEAN ─────────────────────────────────────────────────────────
df = pd.read_csv(TRAIN_CSV)

missing_counts = df.isnull().sum().sort_values(ascending=False)
missing_counts = missing_counts[missing_counts > 0]

df["Age"]      = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df.drop(columns=["Cabin"], inplace=True)   # >77% missing -- drop

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child\n(0-12)", "Teen\n(13-18)", "Adult\n(19-35)",
            "Middle\n(36-60)", "Senior\n(61+)"]
)
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("Dataset shape after cleaning:", df.shape)
print("Overall survival rate:", f"{df['Survived'].mean():.1%}")


# ═══════════════════════════════════════════════════════════════════════════
# CHART 1 -- Overview
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Titanic Dataset -- Overview", fontsize=14, fontweight="bold")

ax = axes[0]
bar_colors = ["#e05c5c", "#f0a832", "#7c7caa"]
bars = ax.bar(missing_counts.index, missing_counts.values, color=bar_colors[:len(missing_counts)])
ax.set_title("Missing Values per Column (before cleaning)")
ax.set_ylabel("Missing count")
for b, v in zip(bars, missing_counts.values):
    pct = v / 891 * 100
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 5,
            f"{v}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, missing_counts.max() * 1.3)

ax = axes[1]
vc = df["Survived"].value_counts().sort_index()
bars2 = ax.bar(["Did Not Survive", "Survived"], vc.values,
               color=[C_DIED, C_SURVIVED], width=0.5)
ax.set_title("Survival Distribution (n=891)")
ax.set_ylabel("Number of passengers")
for b, v in zip(bars2, vc.values):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 5,
            f"{v} ({v/891:.1%})", ha="center", va="bottom", fontweight="bold")
ax.set_ylim(0, vc.max() * 1.25)

fig.tight_layout()
out1 = os.path.join(SCRIPT_DIR, "eda_overview.png")
fig.savefig(out1, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", out1)


# ═══════════════════════════════════════════════════════════════════════════
# CHART 2 -- Survival analysis
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Titanic -- Survival Analysis", fontsize=14, fontweight="bold")


def survival_bars(ax, col, title, order=None):
    grp = df.groupby([col, "Survived"], observed=False).size().unstack(fill_value=0)
    grp.columns = ["Did Not Survive", "Survived"]
    if order:
        grp = grp.reindex(order)
    x = np.arange(len(grp))
    w = 0.35
    ax.bar(x - w/2, grp["Did Not Survive"], w, color=C_DIED,      label="Did Not Survive")
    ax.bar(x + w/2, grp["Survived"],         w, color=C_SURVIVED,  label="Survived")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(grp.index)
    ax.set_ylabel("Passengers")
    ax.legend(fontsize=8)
    for i, idx in enumerate(grp.index):
        total = grp.loc[idx].sum()
        rate  = grp.loc[idx, "Survived"] / total if total else 0
        ax.text(i + w/2, grp.loc[idx, "Survived"] + 3,
                f"{rate:.0%}", ha="center", fontsize=8, color="navy")


survival_bars(axes[0, 0], "Sex",      "Survival by Sex",               order=["male", "female"])
survival_bars(axes[0, 1], "Pclass",   "Survival by Passenger Class",   order=[1, 2, 3])
survival_bars(axes[1, 0], "Embarked", "Survival by Port of Embarkation", order=["S", "C", "Q"])
survival_bars(axes[1, 1], "AgeGroup", "Survival by Age Group")

for ax in axes[1]:
    ax.tick_params(axis='x', labelsize=9)

fig.tight_layout()
out2 = os.path.join(SCRIPT_DIR, "eda_survival_analysis.png")
fig.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", out2)


# ═══════════════════════════════════════════════════════════════════════════
# CHART 3 -- Distributions & Correlation
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle("Titanic -- Distributions & Correlation", fontsize=14, fontweight="bold")

# Age distribution by survival
ax = axes[0, 0]
bins = np.arange(0, 85, 5)
ax.hist(df[df["Survived"]==0]["Age"], bins=bins, alpha=0.7, color=C_DIED,     label="Did Not Survive")
ax.hist(df[df["Survived"]==1]["Age"], bins=bins, alpha=0.7, color=C_SURVIVED, label="Survived")
ax.set_title("Age Distribution by Survival")
ax.set_xlabel("Age")
ax.set_ylabel("Count")
ax.legend()
ax.axvline(df["Age"].median(), color="grey", linestyle="--", alpha=0.7)

# Fare distribution (log scale)
ax = axes[0, 1]
ax.hist(df[df["Survived"]==0]["Fare"], bins=40, alpha=0.7, color=C_DIED,     label="Did Not Survive")
ax.hist(df[df["Survived"]==1]["Fare"], bins=40, alpha=0.7, color=C_SURVIVED, label="Survived")
ax.set_title("Fare Distribution by Survival (log scale)")
ax.set_xlabel("Fare")
ax.set_ylabel("Count")
ax.set_yscale("log")
ax.legend()

# Pclass x Sex survival heatmap
ax = axes[1, 0]
pivot = df.pivot_table(values="Survived", index="Sex", columns="Pclass", aggfunc="mean")
im = ax.imshow(pivot.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax.set_xticks([0,1,2]); ax.set_xticklabels(["1st","2nd","3rd"])
ax.set_yticks([0,1]);   ax.set_yticklabels(pivot.index)
ax.set_title("Survival Rate: Sex x Passenger Class")
ax.set_xlabel("Passenger Class"); ax.set_ylabel("Sex")
plt.colorbar(im, ax=ax, label="Survival rate")
for i in range(pivot.shape[0]):
    for j in range(pivot.shape[1]):
        ax.text(j, i, f"{pivot.values[i,j]:.0%}",
                ha="center", va="center", fontweight="bold")

# Correlation heatmap
ax = axes[1, 1]
num_cols = ["Survived","Pclass","Age","SibSp","Parch","Fare","FamilySize"]
corr = df[num_cols].corr()
im2 = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(num_cols))); ax.set_xticklabels(num_cols, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(num_cols))); ax.set_yticklabels(num_cols, fontsize=8)
ax.set_title("Correlation Heatmap")
plt.colorbar(im2, ax=ax)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr.values[i,j]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if abs(corr.values[i,j]) > 0.5 else "black")

fig.tight_layout()
out3 = os.path.join(SCRIPT_DIR, "eda_distributions.png")
fig.savefig(out3, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", out3)

print("All 3 charts generated successfully.")
