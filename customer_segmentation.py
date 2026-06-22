# ============================================================
#   PROJECT 2: CUSTOMER SEGMENTATION ANALYSIS
#   Algorithm  : K-Means Clustering
#   Dataset    : Mall Customer Segmentation (simulated)
#   College Submission
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings("ignore")

# ── consistent style ─────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#F8F9FA",
    "axes.facecolor"  : "#FFFFFF",
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
    "font.family"     : "DejaVu Sans",
})
PALETTE = ["#E74C3C","#3498DB","#2ECC71","#F39C12","#9B59B6"]

# ============================================================
# STEP 1 — GENERATE / LOAD DATASET
# ============================================================
print("=" * 60)
print("  CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 60)
print("\n[STEP 1] Loading dataset...")

np.random.seed(42)
N = 200

# Simulate 5 natural customer clusters
cluster_params = [
    # (n, age_mu, age_sd, income_mu, income_sd, score_mu, score_sd)
    (45,  30,  5,  30,  8,  75, 12),   # Young, low income, high spenders
    (40,  45,  8,  75, 12,  70, 10),   # Middle-aged, high income, high spenders
    (35,  35,  7,  55, 10,  50,  8),   # Average customers
    (40,  50, 10,  80, 15,  20, 10),   # High income, low spenders (savers)
    (40,  25,  6,  25,  8,  25,  8),   # Young, low income, low spenders
]

segments, ages, incomes, scores, genders = [], [], [], [], []
for i, (n, am, asd, im, isd, sm, ssd) in enumerate(cluster_params):
    segments += [i] * n
    ages    += list(np.clip(np.random.normal(am, asd, n), 18, 70).astype(int))
    incomes += list(np.clip(np.random.normal(im, isd, n),  5,130).round(1))
    scores  += list(np.clip(np.random.normal(sm, ssd, n),  1,100).round(1))
    genders += list(np.random.choice(["Male","Female"], n,
                    p=[0.45,0.55] if i in [0,2] else [0.5,0.5]))

df = pd.DataFrame({
    "CustomerID"   : [f"C{str(i+1).zfill(3)}" for i in range(N)],
    "Gender"       : genders,
    "Age"          : ages,
    "Annual_Income": incomes,   # in $k
    "Spending_Score": scores,   # 1-100
})
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"   ✔  Dataset created: {df.shape[0]} customers, {df.shape[1]} features")
print(df.head(8).to_string(index=False))

# ============================================================
# STEP 2 — DATA CLEANING & PREPROCESSING
# ============================================================
print("\n[STEP 2] Data Cleaning & Preprocessing...")

print(f"   • Missing values : {df.isnull().sum().sum()}")
print(f"   • Duplicates     : {df.duplicated().sum()}")
print(f"   • Age range      : {df['Age'].min()} – {df['Age'].max()}")
print(f"   • Income range   : ${df['Annual_Income'].min()}k – ${df['Annual_Income'].max()}k")
print(f"   • Score range    : {df['Spending_Score'].min()} – {df['Spending_Score'].max()}")

# Encode gender
df["Gender_Code"] = (df["Gender"] == "Female").astype(int)

# Features for clustering
features = ["Annual_Income", "Spending_Score"]
X = df[features].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("   ✔  Data normalized using StandardScaler")

# ============================================================
# STEP 3 — EXPLORATORY DATA ANALYSIS
# ============================================================
print("\n[STEP 3] Exploratory Data Analysis...")

print("\n   Descriptive Statistics:")
print(df[["Age","Annual_Income","Spending_Score"]].describe().round(2).to_string())

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Customer Segmentation Analysis\nExploratory Data Analysis",
             fontsize=16, fontweight="bold", color="#2C3E50", y=1.01)

# 1 — Age distribution
axes[0,0].hist(df["Age"], bins=20, color="#3498DB", edgecolor="white", alpha=0.85)
axes[0,0].set_title("Age Distribution", fontweight="bold")
axes[0,0].set_xlabel("Age"); axes[0,0].set_ylabel("Count")
axes[0,0].axvline(df["Age"].mean(), color="red", linestyle="--",
                  label=f'Mean: {df["Age"].mean():.1f}')
axes[0,0].legend()

# 2 — Income distribution
axes[0,1].hist(df["Annual_Income"], bins=20, color="#2ECC71", edgecolor="white", alpha=0.85)
axes[0,1].set_title("Annual Income Distribution ($k)", fontweight="bold")
axes[0,1].set_xlabel("Annual Income ($k)"); axes[0,1].set_ylabel("Count")
axes[0,1].axvline(df["Annual_Income"].mean(), color="red", linestyle="--",
                  label=f'Mean: ${df["Annual_Income"].mean():.1f}k')
axes[0,1].legend()

# 3 — Spending Score distribution
axes[0,2].hist(df["Spending_Score"], bins=20, color="#E74C3C", edgecolor="white", alpha=0.85)
axes[0,2].set_title("Spending Score Distribution", fontweight="bold")
axes[0,2].set_xlabel("Spending Score (1–100)"); axes[0,2].set_ylabel("Count")
axes[0,2].axvline(df["Spending_Score"].mean(), color="navy", linestyle="--",
                  label=f'Mean: {df["Spending_Score"].mean():.1f}')
axes[0,2].legend()

# 4 — Gender split
gender_counts = df["Gender"].value_counts()
axes[1,0].pie(gender_counts, labels=gender_counts.index,
              autopct="%1.1f%%", colors=["#3498DB","#E91E8C"],
              startangle=90, wedgeprops={"edgecolor":"white","linewidth":2})
axes[1,0].set_title("Gender Distribution", fontweight="bold")

# 5 — Income vs Spending Score scatter
sc = axes[1,1].scatter(df["Annual_Income"], df["Spending_Score"],
                        c=df["Age"], cmap="viridis", alpha=0.7, s=50, edgecolors="none")
plt.colorbar(sc, ax=axes[1,1], label="Age")
axes[1,1].set_title("Income vs Spending Score\n(colored by Age)", fontweight="bold")
axes[1,1].set_xlabel("Annual Income ($k)")
axes[1,1].set_ylabel("Spending Score")

# 6 — Correlation heatmap
corr = df[["Age","Annual_Income","Spending_Score"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1,2], square=True, linewidths=0.5,
            cbar_kws={"shrink":0.8})
axes[1,2].set_title("Correlation Heatmap", fontweight="bold")

plt.tight_layout()
plt.savefig("/home/claude/plot1_eda.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✔  EDA plots saved")

# ============================================================
# STEP 4 — FIND OPTIMAL K (ELBOW + SILHOUETTE)
# ============================================================
print("\n[STEP 4] Finding Optimal Number of Clusters...")

inertias, sil_scores = [], []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Finding Optimal K — Elbow Method & Silhouette Score",
             fontsize=14, fontweight="bold", color="#2C3E50")

ax1.plot(K_range, inertias, "o-", color="#E74C3C", linewidth=2.5, markersize=8)
ax1.set_title("Elbow Method (Inertia)", fontweight="bold")
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("Inertia (WCSS)")
ax1.axvline(5, color="#2ECC71", linestyle="--", linewidth=2, label="Optimal K=5")
ax1.legend()

ax2.plot(K_range, sil_scores, "s-", color="#3498DB", linewidth=2.5, markersize=8)
ax2.set_title("Silhouette Score", fontweight="bold")
ax2.set_xlabel("Number of Clusters (K)")
ax2.set_ylabel("Silhouette Score (higher = better)")
best_k_sil = list(K_range)[sil_scores.index(max(sil_scores))]
ax2.axvline(best_k_sil, color="#2ECC71", linestyle="--", linewidth=2,
            label=f"Best K={best_k_sil} (Score={max(sil_scores):.3f})")
ax2.legend()

plt.tight_layout()
plt.savefig("/home/claude/plot2_elbow.png", dpi=150, bbox_inches="tight")
plt.close()

OPTIMAL_K = 5
print(f"   ✔  Optimal K selected: {OPTIMAL_K}")
print(f"   ✔  Best Silhouette Score: {max(sil_scores):.4f} at K={best_k_sil}")

# ============================================================
# STEP 5 — APPLY K-MEANS CLUSTERING
# ============================================================
print(f"\n[STEP 5] Applying K-Means Clustering (K={OPTIMAL_K})...")

kmeans = KMeans(n_clusters=OPTIMAL_K, init="k-means++", n_init=10,
                max_iter=300, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

final_sil = silhouette_score(X_scaled, df["Cluster"])
print(f"   ✔  Clustering complete | Inertia: {kmeans.inertia_:.2f} | Silhouette: {final_sil:.4f}")

# ── label clusters by centroid characteristics ───────────────
centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)

SEGMENT_NAMES = {}
for i, (inc, score) in enumerate(centers_orig):
    if   inc >= 60 and score >= 60: SEGMENT_NAMES[i] = "💎 High Income – High Spender"
    elif inc >= 60 and score <  40: SEGMENT_NAMES[i] = "💰 High Income – Low Spender (Saver)"
    elif inc <  40 and score >= 60: SEGMENT_NAMES[i] = "🛍️ Low Income – High Spender"
    elif inc <  40 and score <  40: SEGMENT_NAMES[i] = "📉 Low Income – Low Spender"
    else:                            SEGMENT_NAMES[i] = "⚖️ Average Customer"

df["Segment"] = df["Cluster"].map(SEGMENT_NAMES)

print("\n   Cluster Centroids (original scale):")
print(f"   {'Cluster':<8} {'Income ($k)':<14} {'Spending Score':<16} {'Segment'}")
print("   " + "-"*70)
for i, (inc, score) in enumerate(centers_orig):
    print(f"   {i:<8} {inc:<14.1f} {score:<16.1f} {SEGMENT_NAMES[i]}")

# ============================================================
# STEP 6 — VISUALIZE CLUSTERS
# ============================================================
print("\n[STEP 6] Visualizing Clusters...")

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("K-Means Customer Segmentation\nIncome vs Spending Score",
             fontsize=15, fontweight="bold", color="#2C3E50")

for ax in axes:
    for cluster_id in range(OPTIMAL_K):
        mask = df["Cluster"] == cluster_id
        ax.scatter(df.loc[mask, "Annual_Income"],
                   df.loc[mask, "Spending_Score"],
                   c=PALETTE[cluster_id], label=SEGMENT_NAMES[cluster_id],
                   s=70, alpha=0.80, edgecolors="white", linewidth=0.5)

    # Plot centroids
    ax.scatter(centers_orig[:, 0], centers_orig[:, 1],
               c="black", marker="X", s=220, zorder=5,
               label="Centroids", edgecolors="white", linewidth=1.5)

    ax.set_xlabel("Annual Income ($k)", fontsize=11)
    ax.set_ylabel("Spending Score (1–100)", fontsize=11)

axes[0].set_title("All Clusters", fontweight="bold")
axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)

# Right: highlight one cluster at a time (small multiples feel)
axes[1].set_title("Clusters with Boundary Zones", fontweight="bold")
axes[1].axhline(50, color="grey", linestyle=":", linewidth=1, alpha=0.6)
axes[1].axvline(55, color="grey", linestyle=":", linewidth=1, alpha=0.6)
axes[1].text(56, 92, "High Income\nHigh Spender", fontsize=8, color="#2C3E50",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9E79F", alpha=0.7))
axes[1].text(5,  92, "Low Income\nHigh Spender",  fontsize=8, color="#2C3E50",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FADBD8", alpha=0.7))
axes[1].text(56,  3, "Saver / Low\nSpender",       fontsize=8, color="#2C3E50",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#D5E8D4", alpha=0.7))
axes[1].text(5,   3, "Low Income\nLow Spender",    fontsize=8, color="#2C3E50",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#DAE8FC", alpha=0.7))

plt.tight_layout()
plt.savefig("/home/claude/plot3_clusters.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✔  Cluster scatter plot saved")

# ── Age distribution per cluster ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Cluster Deep Dive — Age & Gender Breakdown",
             fontsize=14, fontweight="bold", color="#2C3E50")

# Box plot: Age per cluster
cluster_labels = [SEGMENT_NAMES[i] for i in range(OPTIMAL_K)]
age_data = [df.loc[df["Cluster"]==i, "Age"].values for i in range(OPTIMAL_K)]
bp = axes[0].boxplot(age_data, patch_artist=True,
                     medianprops={"color":"black","linewidth":2})
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.75)
axes[0].set_xticklabels([f"C{i}" for i in range(OPTIMAL_K)])
axes[0].set_title("Age Distribution per Cluster", fontweight="bold")
axes[0].set_xlabel("Cluster"); axes[0].set_ylabel("Age")
legend_handles = [mpatches.Patch(color=PALETTE[i], label=f"C{i}: {SEGMENT_NAMES[i]}")
                  for i in range(OPTIMAL_K)]
axes[0].legend(handles=legend_handles, fontsize=7, loc="upper right")

# Stacked bar: Gender per cluster
gender_cluster = df.groupby(["Cluster","Gender"]).size().unstack(fill_value=0)
gender_cluster.plot(kind="bar", ax=axes[1], color=["#3498DB","#E91E8C"],
                    edgecolor="white", width=0.6)
axes[1].set_title("Gender Distribution per Cluster", fontweight="bold")
axes[1].set_xlabel("Cluster")
axes[1].set_ylabel("Count")
axes[1].set_xticklabels([f"C{i}" for i in gender_cluster.index], rotation=0)
axes[1].legend(title="Gender")

plt.tight_layout()
plt.savefig("/home/claude/plot4_deepdive.png", dpi=150, bbox_inches="tight")
plt.close()
print("   ✔  Deep-dive plots saved")

# ============================================================
# STEP 7 — CLUSTER SUMMARY & BUSINESS INSIGHTS
# ============================================================
print("\n[STEP 7] Cluster Summary & Business Insights")
print("=" * 60)

summary = df.groupby("Cluster").agg(
    Segment        = ("Segment", "first"),
    Customers      = ("CustomerID", "count"),
    Avg_Age        = ("Age", "mean"),
    Avg_Income     = ("Annual_Income", "mean"),
    Avg_Score      = ("Spending_Score", "mean"),
).reset_index()

print("\n   Cluster Summary Table:")
print(f"   {'C':<4} {'Segment':<38} {'#':<6} {'Age':<6} {'Income':<10} {'Score'}")
print("   " + "-"*75)
for _, row in summary.iterrows():
    print(f"   {int(row.Cluster):<4} {row.Segment:<38} {int(row.Customers):<6} "
          f"{row.Avg_Age:<6.1f} ${row.Avg_Income:<9.1f} {row.Avg_Score:.1f}")

insights = {
    "💎 High Income – High Spender":
        "Premium customers → Priority target for luxury products & VIP loyalty programs.",
    "💰 High Income – Low Spender (Saver)":
        "Affluent but cautious → Target with exclusive deals, investment-value products.",
    "🛍️ Low Income – High Spender":
        "Impulse buyers → Offer EMI schemes, discount coupons, flash sales.",
    "📉 Low Income – Low Spender":
        "Budget-conscious → Engage with value-for-money deals and awareness campaigns.",
    "⚖️ Average Customer":
        "Middle segment → Upsell with personalized recommendations and loyalty points.",
}

print("\n   Business Insights & Marketing Strategies:")
print("   " + "=" * 60)
for seg, tip in insights.items():
    print(f"\n   {seg}")
    print(f"   → {tip}")

# ── Final summary chart (bar chart of cluster sizes) ─────────
fig, ax = plt.subplots(figsize=(12, 5))
fig.patch.set_facecolor("#F8F9FA")
bars = ax.bar(summary["Segment"], summary["Customers"],
              color=PALETTE, edgecolor="white", linewidth=1.5, width=0.55)
for bar, val in zip(bars, summary["Customers"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(int(val)), ha="center", va="bottom", fontweight="bold", fontsize=11)
ax.set_title("Customer Count per Segment", fontsize=14, fontweight="bold", color="#2C3E50", pad=12)
ax.set_xlabel("Segment", fontsize=11)
ax.set_ylabel("Number of Customers", fontsize=11)
ax.set_xticklabels(summary["Segment"], rotation=15, ha="right", fontsize=9)
ax.set_ylim(0, summary["Customers"].max() + 8)
plt.tight_layout()
plt.savefig("/home/claude/plot5_summary.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n   ✔  Summary bar chart saved")

# ── Save results to CSV ──────────────────────────────────────
df.to_csv("/home/claude/customer_segments_output.csv", index=False)
print("   ✔  Segmented data saved → customer_segments_output.csv")

print("\n" + "=" * 60)
print("  ✅  PROJECT COMPLETE — ALL OUTPUTS GENERATED")
print("=" * 60)
print("""
  Output Files:
  ├── customer_segmentation.py      ← Main Python script (this file)
  ├── plot1_eda.png                 ← Exploratory Data Analysis (6 charts)
  ├── plot2_elbow.png               ← Elbow Method + Silhouette Score
  ├── plot3_clusters.png            ← K-Means Cluster Scatter Plot
  ├── plot4_deepdive.png            ← Age & Gender breakdown per cluster
  ├── plot5_summary.png             ← Customer count per segment
  └── customer_segments_output.csv  ← Full dataset with cluster labels
""")
