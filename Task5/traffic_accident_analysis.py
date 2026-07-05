"""
Task-05 (Prodigy InfoTech Data Science Internship)
Analyze traffic accident data to identify patterns related to road conditions,
weather, and time of day. Visualize accident hotspots and contributing factors.

Dataset: US_Accidents_March23.csv (~7.7M records)
Sample:  Every 10th row (~770K records) for fast, representative analysis.

Outputs:
  ta_severity_time.png   -- severity distribution + day/night + hour of day
  ta_time_heatmap.png    -- weekday x hour heatmap + monthly trend
  ta_weather.png         -- top weather conditions + temperature by severity
  ta_road_features.png   -- road infrastructure at accident sites
  ta_hotspots.png        -- top states + top cities

Run:
    python3 traffic_accident_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
candidate_paths = [
    os.path.join(SCRIPT_DIR, "US_Accidents_March23.csv"),
    os.path.join(SCRIPT_DIR, "archive (11)", "US_Accidents_March23.csv"),
]

DATA_PATH = next((p for p in candidate_paths if os.path.exists(p)), None)
if DATA_PATH is None:
    raise FileNotFoundError(
        "US accident dataset not found. Expected US_Accidents_March23.csv in the task folder or in 'archive (11)'."
    )

SEV_COLORS = {1:"#4caf50", 2:"#ff9800", 3:"#f44336", 4:"#7b0000"}
PALETTE    = ["#3b4cca","#e8743b","#4caf50","#9c27b0","#00bcd4",
              "#ff5722","#607d8b","#795548","#8bc34a","#ffc107",
              "#e91e63","#009688","#ff9800"]

ROAD_FEATS = ["Amenity","Bump","Crossing","Give_Way","Junction",
              "No_Exit","Railway","Roundabout","Station","Stop",
              "Traffic_Calming","Traffic_Signal","Turning_Loop"]

USECOLS = (["Severity","Start_Time","Sunrise_Sunset",
            "Weather_Condition","State","City","Temperature(F)"]
           + ROAD_FEATS)

print("Reading 10% sample...")
df = pd.read_csv(DATA_PATH,
                 usecols=USECOLS,
                 nrows=500000,
                 low_memory=False)
df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
df = df.dropna(subset=["Start_Time"])
df["Hour"]    = df["Start_Time"].dt.hour
df["Weekday"] = df["Start_Time"].dt.dayofweek   # 0=Mon
df["Month"]   = df["Start_Time"].dt.to_period("M").astype(str)

print(f"Sample size: {len(df):,} rows")

# ════════════════════════════════════════════════════════════════════════════
# CHART 1 – Severity + Day/Night + Hour
# ════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("US Traffic Accidents — Severity & Time of Day", fontsize=14, fontweight="bold")

# Severity
ax = axes[0]
svc = df["Severity"].value_counts().sort_index()
clrs = [SEV_COLORS.get(s,"grey") for s in svc.index]
bars = ax.bar([f"Sev {s}" for s in svc.index], svc.values, color=clrs, width=0.6)
ax.set_title("Accidents by Severity")
ax.set_ylabel("Count (sample)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1e3:.0f}K"))
for b,v in zip(bars,svc.values):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
            f"{v:,}", ha="center", fontsize=8)

# Day vs Night
ax = axes[1]
dn = df["Sunrise_Sunset"].value_counts()
ax.pie(dn.values, labels=dn.index, colors=["#FFD700","#2c3e6b"],
       autopct="%1.1f%%", startangle=90)
ax.set_title("Day vs Night Accidents")

# Hour of day
ax = axes[2]
hc = df.groupby("Hour").size()
ax.bar(hc.index, hc.values, color="#3b4cca", alpha=0.85)
ax.set_title("Accidents by Hour of Day")
ax.set_xlabel("Hour (24h)")
ax.set_ylabel("Count (sample)")
ax.set_xticks(range(0,24,3))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x/1e3:.0f}K"))
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
p1 = os.path.join(SCRIPT_DIR, "ta_severity_time.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", p1)

# ════════════════════════════════════════════════════════════════════════════
# CHART 2 – Weekday x Hour heatmap + Monthly trend
# ════════════════════════════════════════════════════════════════════════════
heatmap = df.groupby(["Weekday","Hour"]).size().unstack(fill_value=0)
# pad missing hours/days
heatmap = heatmap.reindex(range(7), fill_value=0)
heatmap = heatmap.reindex(columns=range(24), fill_value=0)

monthly = df.groupby("Month").size().sort_index()

fig, axes = plt.subplots(2, 1, figsize=(14, 10))
fig.suptitle("US Traffic Accidents — Temporal Patterns", fontsize=14, fontweight="bold")

ax = axes[0]
im = ax.imshow(heatmap.values/1000, cmap="YlOrRd", aspect="auto")
ax.set_yticks(range(7))
ax.set_yticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
ax.set_xticks(range(0,24,2))
ax.set_xticklabels([f"{h:02d}:00" for h in range(0,24,2)], rotation=30, ha="right")
ax.set_title("Accident Heatmap: Weekday × Hour of Day (thousands)")
plt.colorbar(im, ax=ax, label="Accidents (thousands)")

ax = axes[1]
x = range(len(monthly))
ax.bar(x, monthly.values/1000, color="#3b4cca", alpha=0.8)
ax.set_title("Monthly Accident Count (2016–2023)")
ax.set_ylabel("Accidents (thousands, sample)")
step = max(1, len(monthly)//20)
ax.set_xticks(range(0, len(monthly), step))
ax.set_xticklabels(list(monthly.index)[::step], rotation=45, ha="right", fontsize=7)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
p2 = os.path.join(SCRIPT_DIR, "ta_time_heatmap.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", p2)

# ════════════════════════════════════════════════════════════════════════════
# CHART 3 – Weather conditions + Temperature by severity
# ════════════════════════════════════════════════════════════════════════════
top_wc = df["Weather_Condition"].value_counts().head(15)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("US Traffic Accidents — Weather Analysis", fontsize=14, fontweight="bold")

ax = axes[0]
bars = ax.barh(top_wc.index[::-1], top_wc.values[::-1]/1e3, color="#3b4cca", alpha=0.85)
ax.set_title("Top 15 Weather Conditions During Accidents")
ax.set_xlabel("Accidents (thousands, sample)")
for b,v in zip(bars, top_wc.values[::-1]/1e3):
    ax.text(b.get_width()*1.01, b.get_y()+b.get_height()/2,
            f"{v:.1f}K", va="center", fontsize=8)
ax.set_xlim(0, top_wc.values.max()/1e3*1.22)

ax = axes[1]
bp_data = [df[df["Severity"]==s]["Temperature(F)"].dropna().values for s in [1,2,3,4]]
bp = ax.boxplot(bp_data, patch_artist=True, showfliers=False,
                medianprops=dict(color="black",linewidth=2))
for patch,sev in zip(bp["boxes"],[1,2,3,4]):
    patch.set_facecolor(SEV_COLORS[sev]); patch.set_alpha(0.8)
ax.set_xticklabels([f"Severity {s}" for s in [1,2,3,4]])
ax.set_title("Temperature Distribution by Accident Severity")
ax.set_ylabel("Temperature (°F)")
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()
p3 = os.path.join(SCRIPT_DIR, "ta_weather.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", p3)

# ════════════════════════════════════════════════════════════════════════════
# CHART 4 – Road infrastructure features
# ════════════════════════════════════════════════════════════════════════════
rf_counts = {f: (df[f]==True).sum() for f in ROAD_FEATS}
rf_s = sorted(rf_counts.items(), key=lambda x: x[1], reverse=True)
rf_labels = [r[0] for r in rf_s][::-1]
rf_vals   = [r[1] for r in rf_s][::-1]

fig, ax = plt.subplots(figsize=(11, 7))
colors_rf = [PALETTE[i % len(PALETTE)] for i in range(len(rf_labels))]
bars = ax.barh(rf_labels, [v/1e3 for v in rf_vals], color=colors_rf)
ax.set_title("Road Infrastructure Features Present at Accident Locations",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Accidents (thousands, sample)")
for b,v in zip(bars, [v/1e3 for v in rf_vals]):
    ax.text(b.get_width()*1.01, b.get_y()+b.get_height()/2,
            f"{v:.1f}K", va="center", fontsize=9)
ax.set_xlim(0, max(rf_vals)/1e3*1.22)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
p4 = os.path.join(SCRIPT_DIR, "ta_road_features.png")
fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", p4)

# ════════════════════════════════════════════════════════════════════════════
# CHART 5 – Hotspots: top states + top cities
# ════════════════════════════════════════════════════════════════════════════
top_states = df["State"].value_counts().head(20)
top_cities = df["City"].value_counts().head(15)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("US Traffic Accident Hotspots", fontsize=14, fontweight="bold")

ax = axes[0]
bars = ax.barh(top_states.index[::-1], top_states.values[::-1]/1e3, color="#e8743b")
ax.set_title("Top 20 States by Accident Count")
ax.set_xlabel("Accidents (thousands, sample)")
for b,v in zip(bars, top_states.values[::-1]/1e3):
    ax.text(b.get_width()*1.01, b.get_y()+b.get_height()/2,
            f"{v:.0f}K", va="center", fontsize=8)
ax.set_xlim(0, top_states.values.max()/1e3*1.2)

ax = axes[1]
bars2 = ax.barh(top_cities.index[::-1], top_cities.values[::-1]/1e3, color="#3b4cca")
ax.set_title("Top 15 Cities by Accident Count")
ax.set_xlabel("Accidents (thousands, sample)")
for b,v in zip(bars2, top_cities.values[::-1]/1e3):
    ax.text(b.get_width()*1.01, b.get_y()+b.get_height()/2,
            f"{v:.1f}K", va="center", fontsize=8)
ax.set_xlim(0, top_cities.values.max()/1e3*1.2)

fig.tight_layout()
p5 = os.path.join(SCRIPT_DIR, "ta_hotspots.png")
fig.savefig(p5, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", p5)

print(f"\nAll 5 charts generated from {len(df):,} sampled records.")
