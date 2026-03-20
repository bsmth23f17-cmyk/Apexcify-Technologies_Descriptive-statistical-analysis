import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats
from sklearn.datasets import load_iris
import os

# ============================================================
# 1. LOAD DATASET
# ============================================================

def load_data():
    """Load the Iris dataset (no internet / no CSV required)."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    # Rename columns to match the classic seaborn format
    df.columns = ["sepal_length", "sepal_width",
                  "petal_length", "petal_width", "species"]
    df["species"] = df["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})
    return df

df = load_data()

print("=" * 55)
print("        TASK 4 — ADVANCED STATISTICAL ANALYSIS")
print("=" * 55)

print("\n📦 DATASET OVERVIEW")
print("-" * 40)
print("First 5 Rows:\n", df.head())
print("\nShape:", df.shape)
print("\nColumn Names:", list(df.columns))
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# ============================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================

def descriptive_stats(data):
    """Calculate and display full descriptive statistics."""
    print("\n📊 DESCRIPTIVE STATISTICS")
    print("-" * 40)
    print(data.describe())

    print("\n  Mean:\n", data.mean(numeric_only=True).round(3))
    print("\n  Median:\n", data.median(numeric_only=True).round(3))
    print("\n  Standard Deviation:\n", data.std(numeric_only=True).round(3))
    print("\n  Min Values:\n", data.min(numeric_only=True))
    print("\n  Max Values:\n", data.max(numeric_only=True))
    print("\n  Skewness:\n", data.skew(numeric_only=True).round(3))
    print("\n  Kurtosis:\n", data.kurtosis(numeric_only=True).round(3))

descriptive_stats(df)

# ============================================================
# 3. GROUPED ANALYSIS (BY SPECIES)
# ============================================================

print("\n🌿 GROUPED ANALYSIS (BY SPECIES)")
print("-" * 40)
grouped = df.groupby("species").agg(["mean", "std", "min", "max"]).round(3)
print(grouped)

# ============================================================
# 4. CORRELATION ANALYSIS
# ============================================================

print("\n🔗 CORRELATION MATRIX")
print("-" * 40)
corr = df.corr(numeric_only=True)
print(corr.round(3))

# ============================================================
# 5. OUTLIER DETECTION (IQR METHOD)
# ============================================================

print("\n🚨 OUTLIER DETECTION (IQR METHOD)")
print("-" * 40)
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"  {col:20s} → Outliers: {len(outliers):>3}  |  "
          f"IQR: {IQR:.3f}  |  Range: [{lower:.3f}, {upper:.3f}]")

# ============================================================
# 6. CONFIDENCE INTERVALS (95%)
# ============================================================

print("\n📐 95% CONFIDENCE INTERVALS")
print("-" * 40)

for col in numeric_cols:
    mean = df[col].mean()
    std  = df[col].std()
    n    = len(df)
    z    = stats.norm.ppf(0.975)
    margin = z * (std / np.sqrt(n))
    print(f"  {col:20s} → [{mean - margin:.4f},  {mean + margin:.4f}]  "
          f"(mean = {mean:.4f})")

# ============================================================
# 7. HYPOTHESIS TESTING
# H0: mean sepal_length == 5.8
# ============================================================

print("\n🧪 HYPOTHESIS TESTING (One-Sample t-test)")
print("-" * 40)
print("  H0: Mean sepal_length = 5.8")
print("  H1: Mean sepal_length ≠ 5.8")

t_stat, p_value = stats.ttest_1samp(df["sepal_length"], 5.8)
alpha = 0.05
print(f"\n  T-Statistic : {t_stat:.4f}")
print(f"  P-Value     : {p_value:.4f}")
if p_value < alpha:
    print("  ✅ Result: Reject H0 — mean is significantly different from 5.8")
else:
    print("  ❌ Result: Fail to reject H0 — no significant difference from 5.8")

# ============================================================
# 8. ANOVA TEST (Species comparison)
# ============================================================

print("\n📈 ONE-WAY ANOVA (sepal_length across species)")
print("-" * 40)

groups = [group["sepal_length"].values
          for _, group in df.groupby("species")]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"  F-Statistic : {f_stat:.4f}")
print(f"  P-Value     : {p_anova:.6f}")
if p_anova < 0.05:
    print("  ✅ Result: Significant difference in sepal_length across species")
else:
    print("  ❌ Result: No significant difference across species")

# ============================================================
# 9. VISUALIZATIONS (all in one figure)
# ============================================================

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor("#0f0f1a")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

ACCENT   = "#00e5ff"
PALETTE  = ["#ff6b9d", "#c0392b", "#f39c12", "#00e5ff"]
BG       = "#1a1a2e"
TEXT_COL = "#e0e0e0"

plt.rcParams.update({
    "text.color": TEXT_COL,
    "axes.labelcolor": TEXT_COL,
    "xtick.color": TEXT_COL,
    "ytick.color": TEXT_COL,
})

def style_ax(ax, title):
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    ax.set_title(title, color=ACCENT, fontsize=11, fontweight="bold", pad=8)

# --- Plot 1: Correlation Heatmap ---
ax1 = fig.add_subplot(gs[0, 0])
mask = np.zeros_like(corr)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=ax1, linewidths=0.5, linecolor="#0f0f1a",
            annot_kws={"size": 9})
style_ax(ax1, "Correlation Heatmap")

# --- Plots 2-5: Distribution Histograms ---
positions = [(0,1), (0,2), (1,0), (1,1)]
for i, col in enumerate(numeric_cols):
    r, c = positions[i]
    ax = fig.add_subplot(gs[r, c])
    ax.set_facecolor(BG)
    ax.hist(df[col], bins=20, color=PALETTE[i], alpha=0.75, edgecolor="#0f0f1a")

    kde_x = np.linspace(df[col].min(), df[col].max(), 200)
    kde = stats.gaussian_kde(df[col])
    ax2 = ax.twinx()
    ax2.plot(kde_x, kde(kde_x), color="white", linewidth=1.5, linestyle="--")
    ax2.set_yticks([])
    ax2.set_facecolor(BG)

    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")
    ax.set_title(f"Distribution: {col}", color=PALETTE[i],
                 fontsize=10, fontweight="bold", pad=6)
    ax.tick_params(colors=TEXT_COL)

# --- Plot 6: Boxplots by Species ---
ax6 = fig.add_subplot(gs[1, 2])
ax6.set_facecolor(BG)
melted = df.melt(id_vars="species", var_name="feature", value_name="value")
species_list = df["species"].unique()
colors_sp = {"setosa": "#ff6b9d", "versicolor": "#00e5ff", "virginica": "#f39c12"}
for sp in species_list:
    sub = melted[melted["species"] == sp]
    features = sub["feature"].unique()
    positions_box = np.arange(len(features)) + list(species_list).index(sp) * 0.28
    ax6.boxplot([sub[sub["feature"] == f]["value"].values for f in features],
                positions=positions_box, widths=0.22,
                patch_artist=True,
                boxprops=dict(facecolor=colors_sp[sp], alpha=0.7),
                medianprops=dict(color="white", linewidth=2),
                whiskerprops=dict(color=TEXT_COL),
                capprops=dict(color=TEXT_COL),
                flierprops=dict(marker="o", color=colors_sp[sp], markersize=3))
ax6.set_xticks(np.arange(len(features)) + 0.28)
ax6.set_xticklabels([f[:8] for f in features], rotation=20, fontsize=8)
for spine in ax6.spines.values():
    spine.set_edgecolor("#333355")
ax6.set_title("Boxplots by Species", color=ACCENT, fontsize=10, fontweight="bold")
ax6.tick_params(colors=TEXT_COL)

# --- Plot 7: Grouped Mean Bar Chart ---
ax7 = fig.add_subplot(gs[2, 0])
ax7.set_facecolor(BG)
gm = df.groupby("species").mean(numeric_only=True)
x = np.arange(len(gm.columns))
width = 0.25
for i, sp in enumerate(gm.index):
    bars = ax7.bar(x + i*width, gm.loc[sp], width,
                   label=sp, color=list(colors_sp.values())[i], alpha=0.8)
ax7.set_xticks(x + width)
ax7.set_xticklabels([c[:8] for c in gm.columns], rotation=20, fontsize=8)
ax7.legend(fontsize=8, facecolor="#1a1a2e", edgecolor="#333355",
           labelcolor=TEXT_COL)
for spine in ax7.spines.values():
    spine.set_edgecolor("#333355")
ax7.set_title("Group Mean Comparison", color=ACCENT, fontsize=10, fontweight="bold")
ax7.tick_params(colors=TEXT_COL)

# --- Plot 8: Scatter petal_length vs petal_width ---
ax8 = fig.add_subplot(gs[2, 1])
ax8.set_facecolor(BG)
for sp in species_list:
    sub = df[df["species"] == sp]
    ax8.scatter(sub["petal_length"], sub["petal_width"],
                label=sp, color=colors_sp[sp], alpha=0.7, s=30)
# regression line
m, b, r, p, _ = stats.linregress(df["petal_length"], df["petal_width"])
xr = np.linspace(df["petal_length"].min(), df["petal_length"].max(), 100)
ax8.plot(xr, m*xr + b, color="white", linewidth=1.5, linestyle="--",
         label=f"r={r:.2f}")
ax8.set_xlabel("Petal Length", fontsize=9)
ax8.set_ylabel("Petal Width", fontsize=9)
ax8.legend(fontsize=7, facecolor="#1a1a2e", edgecolor="#333355",
           labelcolor=TEXT_COL)
for spine in ax8.spines.values():
    spine.set_edgecolor("#333355")
ax8.set_title("Petal Length vs Width", color=ACCENT, fontsize=10, fontweight="bold")
ax8.tick_params(colors=TEXT_COL)

# --- Plot 9: Confidence Intervals ---
ax9 = fig.add_subplot(gs[2, 2])
ax9.set_facecolor(BG)
means, lows, highs, labels_ci = [], [], [], []
for col in numeric_cols:
    mean = df[col].mean()
    std  = df[col].std()
    n    = len(df)
    z    = stats.norm.ppf(0.975)
    margin = z * (std / np.sqrt(n))
    means.append(mean)
    lows.append(margin)
    highs.append(margin)
    labels_ci.append(col[:8])
y_pos = np.arange(len(numeric_cols))
ax9.barh(y_pos, means, xerr=[lows, highs], color=PALETTE,
         alpha=0.8, capsize=5, error_kw=dict(ecolor="white", capthick=1.5))
ax9.set_yticks(y_pos)
ax9.set_yticklabels(labels_ci, fontsize=9)
for spine in ax9.spines.values():
    spine.set_edgecolor("#333355")
ax9.set_title("95% Confidence Intervals", color=ACCENT, fontsize=10, fontweight="bold")
ax9.tick_params(colors=TEXT_COL)

# --- Main title ---
fig.suptitle("TASK 4 — Advanced Descriptive Statistical Analysis  |  Iris Dataset",
             color="white", fontsize=14, fontweight="bold", y=0.98)

# Create the directory if it doesn't exist
os.makedirs('/mnt/user-data/outputs/', exist_ok=True)

plt.savefig("/mnt/user-data/outputs/task4_statistical_dashboard.png",
            dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.show()
print("\n  📸 Dashboard saved as: task4_statistical_dashboard.png")

# ============================================================
# 10. KEY INSIGHTS
# ============================================================

print("\n💡 KEY INSIGHTS")
print("=" * 55)
print(f"  • Dataset: {len(df)} observations, {len(df.columns)-1} numeric features + 1 species label")
print(f"  • No missing values found — dataset is clean.")
print()

top_corr = (corr.unstack()
            .reset_index()
            .rename(columns={0: "r", "level_0": "f1", "level_1": "f2"})
            .query("f1 != f2")
            .assign(abs_r=lambda x: x["r"].abs())
            .sort_values("abs_r", ascending=False)
            .drop_duplicates(subset="abs_r")
            .head(3))

print("  🔗 Strongest Correlations:")
for _, row in top_corr.iterrows():
    print(f"     {row['f1']} ↔ {row['f2']}: r = {row['r']:.3f}")

print()
print("  🌿 Species Mean Sepal Length:")
for sp, val in df.groupby("species")["sepal_length"].mean().items():
    print(f"     {sp:12s}: {val:.3f} cm")

print()
print("  🧪 Hypothesis Test: Mean sepal_length vs 5.8")
print(f"     p-value = {p_value:.4f}  →  "
      + ("Reject H0" if p_value < 0.05 else "Fail to reject H0"))

print()
print("  📈 ANOVA: Sepal length differs significantly across species")
print(f"     F = {f_stat:.2f},  p = {p_anova:.6f}")
print()
print("=" * 55)
print("        ✅ TASK 4 COMPLETED SUCCESSFULLY")
print("=" * 55)