"""
Task-04 (Prodigy InfoTech Data Science Internship)
Analyze and visualize sentiment patterns in social media (Twitter) data
to understand public opinion and attitudes towards specific topics or brands.

Dataset: twitter_training.csv (74,682 tweets, 4 columns)
Columns: id, entity (brand/topic), sentiment (Positive/Negative/Neutral/Irrelevant), text

Outputs (written next to this script):
  sa_sentiment_distribution.png  -- overall sentiment breakdown (pie + bar)
  sa_sentiment_by_brand.png      -- sentiment % heatmap for top 15 brands
  sa_stacked_brands.png          -- stacked bar of sentiment counts per brand
  sa_wordcloud.png               -- word clouds: Positive vs Negative tweets
  sa_tweet_length.png            -- tweet length distribution by sentiment

Run:
    python3 sentiment_analysis.py
"""

import os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from wordcloud import WordCloud, STOPWORDS

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
candidate_paths = [
    os.path.join(SCRIPT_DIR, "twitter_training.csv"),
    os.path.join(SCRIPT_DIR, "archive (10)", "twitter_training.csv"),
    os.path.join(SCRIPT_DIR, "archive (10)", "twitter_validation.csv"),
]

TRAIN_CSV = next((p for p in candidate_paths if os.path.exists(p)), None)
if TRAIN_CSV is None:
    raise FileNotFoundError(
        "Twitter training dataset not found. Expected twitter_training.csv in the task folder or in 'archive (10)'."
    )

# â”€â”€ palette â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
SENT_COLORS = {
    "Positive":   "#4caf50",
    "Negative":   "#f44336",
    "Neutral":    "#2196f3",
    "Irrelevant": "#9e9e9e",
}

# â”€â”€ 1. LOAD & CLEAN â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
df = pd.read_csv(TRAIN_CSV, header=None,
                 names=["id", "entity", "sentiment", "text"])
df["text"] = df["text"].fillna("")
df["text_clean"] = df["text"].apply(
    lambda t: re.sub(r"http\S+|@\w+|#\w+|[^a-zA-Z\s]", " ", str(t)).lower()
)
df["word_count"] = df["text_clean"].str.split().str.len()
df["char_count"] = df["text"].str.len()

print(f"Shape: {df.shape}")
print(df["sentiment"].value_counts())

# â”€â”€ CHART 1: Overall sentiment distribution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle("Twitter Sentiment Analysis â€” Overall Distribution", fontsize=14, fontweight="bold")

vc = df["sentiment"].value_counts()
colors = [SENT_COLORS[s] for s in vc.index]

# Pie
axes[0].pie(vc.values, labels=vc.index, colors=colors, autopct="%1.1f%%",
            startangle=140, textprops={"fontsize": 11})
axes[0].set_title("Sentiment Share")

# Bar
bars = axes[1].bar(vc.index, vc.values, color=colors, width=0.6)
axes[1].set_title("Sentiment Counts (74,682 tweets)")
axes[1].set_ylabel("Number of tweets")
for b, v in zip(bars, vc.values):
    axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 200,
                 f"{v:,}", ha="center", fontsize=9, fontweight="bold")
axes[1].set_ylim(0, vc.max() * 1.18)

fig.tight_layout()
p1 = os.path.join(SCRIPT_DIR, "sa_sentiment_distribution.png")
fig.savefig(p1, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", p1)

# â”€â”€ CHART 2: Sentiment % heatmap per brand â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
top_entities = df["entity"].value_counts().head(15).index
df_top = df[df["entity"].isin(top_entities)]

pivot = (df_top.groupby(["entity", "sentiment"])
         .size()
         .unstack(fill_value=0))
pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
# Order rows by Positive %
pivot_pct = pivot_pct.sort_values("Positive", ascending=True)
col_order = ["Positive", "Neutral", "Negative", "Irrelevant"]
pivot_pct = pivot_pct[[c for c in col_order if c in pivot_pct.columns]]

fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(pivot_pct.values, cmap="RdYlGn", vmin=0, vmax=70, aspect="auto")
ax.set_xticks(range(len(pivot_pct.columns)))
ax.set_xticklabels(pivot_pct.columns, fontsize=11)
ax.set_yticks(range(len(pivot_pct.index)))
ax.set_yticklabels(pivot_pct.index, fontsize=9)
ax.set_title("Sentiment Distribution (%) by Brand/Topic â€” Top 15", fontsize=13, fontweight="bold")
plt.colorbar(im, ax=ax, label="% of tweets")
for i in range(len(pivot_pct.index)):
    for j in range(len(pivot_pct.columns)):
        val = pivot_pct.values[i, j]
        ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                fontsize=8, color="black" if val < 50 else "white")
fig.tight_layout()
p2 = os.path.join(SCRIPT_DIR, "sa_sentiment_by_brand.png")
fig.savefig(p2, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", p2)

# â”€â”€ CHART 3: Stacked bar â€” sentiment counts per brand â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
pivot_counts = (df_top.groupby(["entity","sentiment"])
                .size().unstack(fill_value=0))
pivot_counts = pivot_counts[[c for c in col_order if c in pivot_counts.columns]]
pivot_counts = pivot_counts.loc[pivot_pct.index]  # same order

fig, ax = plt.subplots(figsize=(13, 7))
bottom = np.zeros(len(pivot_counts))
for sent in pivot_counts.columns:
    vals = pivot_counts[sent].values
    ax.bar(pivot_counts.index, vals, bottom=bottom,
           color=SENT_COLORS[sent], label=sent, width=0.7)
    for i, (v, b) in enumerate(zip(vals, bottom)):
        if v > 80:
            ax.text(i, b + v/2, str(v), ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")
    bottom += vals

ax.set_title("Sentiment Count by Brand/Topic (Top 15)", fontsize=13, fontweight="bold")
ax.set_ylabel("Number of tweets")
ax.set_xticks(range(len(pivot_counts.index)))
ax.set_xticklabels(pivot_counts.index, rotation=35, ha="right", fontsize=9)
ax.legend(loc="upper right")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
fig.tight_layout()
p3 = os.path.join(SCRIPT_DIR, "sa_stacked_brands.png")
fig.savefig(p3, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", p3)

# â”€â”€ CHART 4: Word clouds â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
stopwords = STOPWORDS | {"game","will","one","now","get","got","can","amp",
                         "just","like","go","im","ive","via","said","say",
                         "time","day","year","new","great","good"}

def make_wc(text_series, color):
    corpus = " ".join(text_series)
    return WordCloud(
        width=800, height=400,
        background_color="white",
        stopwords=stopwords,
        colormap=color,
        max_words=120,
        collocations=False,
    ).generate(corpus)

wc_pos = make_wc(df[df["sentiment"]=="Positive"]["text_clean"], "Greens")
wc_neg = make_wc(df[df["sentiment"]=="Negative"]["text_clean"], "Reds")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Word Clouds: Positive vs Negative Tweets", fontsize=14, fontweight="bold")
axes[0].imshow(wc_pos, interpolation="bilinear")
axes[0].set_title("Positive Tweets", fontsize=12, color=SENT_COLORS["Positive"])
axes[0].axis("off")
axes[1].imshow(wc_neg, interpolation="bilinear")
axes[1].set_title("Negative Tweets", fontsize=12, color=SENT_COLORS["Negative"])
axes[1].axis("off")
fig.tight_layout()
p4 = os.path.join(SCRIPT_DIR, "sa_wordcloud.png")
fig.savefig(p4, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", p4)

# â”€â”€ CHART 5: Tweet length by sentiment â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle("Tweet Length by Sentiment", fontsize=14, fontweight="bold")

order = ["Positive", "Neutral", "Negative", "Irrelevant"]
colors_list = [SENT_COLORS[s] for s in order]

# Boxplot â€” word count
data_words = [df[df["sentiment"]==s]["word_count"].dropna().values for s in order]
bp = axes[0].boxplot(data_words, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", linewidth=2))
for patch, color in zip(bp["boxes"], colors_list):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)
axes[0].set_xticklabels(order)
axes[0].set_title("Word Count Distribution")
axes[0].set_ylabel("Words per tweet")
axes[0].grid(axis="y", alpha=0.3)

# Mean char count bar
mean_chars = [df[df["sentiment"]==s]["char_count"].mean() for s in order]
bars2 = axes[1].bar(order, mean_chars, color=colors_list, width=0.6)
axes[1].set_title("Average Character Count per Tweet")
axes[1].set_ylabel("Avg characters")
for b, v in zip(bars2, mean_chars):
    axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                 f"{v:.1f}", ha="center", fontsize=9, fontweight="bold")
axes[1].set_ylim(0, max(mean_chars) * 1.2)
axes[1].grid(axis="y", alpha=0.3)

fig.tight_layout()
p5 = os.path.join(SCRIPT_DIR, "sa_tweet_length.png")
fig.savefig(p5, dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved:", p5)

print("\nAll 5 charts generated successfully.")
pos_pct = vc.get("Positive",0)/vc.sum()*100
neg_pct = vc.get("Negative",0)/vc.sum()*100
print(f"Overall: {pos_pct:.1f}% Positive | {neg_pct:.1f}% Negative")