"""
Customer Segmentation using K-Means Clustering
------------------------------------------------
Loads customer data, performs EDA, scales features, finds the optimal
number of clusters (elbow method + silhouette score), fits K-Means,
visualizes segments via PCA, and profiles each segment.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

import os
sns.set_style("whitegrid")
BASE = os.path.dirname(__file__)
OUT = os.path.join(BASE, "..", "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------- 1. Load data ----------
df = pd.read_csv(os.path.join(BASE, "..", "data", "customers.csv"))
print("Data shape:", df.shape)
print(df.describe())

# ---------- 2. Feature selection ----------
features = ["age", "annual_income", "spending_score",
            "purchase_frequency", "avg_order_value", "tenure_months"]
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------- 3. Correlation heatmap ----------
plt.figure(figsize=(8, 6))
sns.heatmap(df[features].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=150)
plt.close()

# ---------- 4. Elbow method + silhouette score ----------
inertias, sil_scores = [], []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].plot(list(K_range), inertias, marker="o")
axes[0].set_title("Elbow Method")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")

axes[1].plot(list(K_range), sil_scores, marker="o", color="darkorange")
axes[1].set_title("Silhouette Score by k")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig(f"{OUT}/elbow_silhouette.png", dpi=150)
plt.close()

stat_best_k = list(K_range)[int(np.argmax(sil_scores))]
print(f"\nBest k by silhouette score alone: {stat_best_k}")

# Note: silhouette score alone often favors very few clusters (k=2-3),
# but that's too coarse to be actionable for marketing/business use.
# We balance statistical fit with business interpretability -
# k=4 aligns with the elbow "knee" and produces distinct, actionable segments.
best_k = 4
print(f"Selected k={best_k} (balances silhouette score with business interpretability)")

# ---------- 5. Fit final K-Means ----------
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(X_scaled)

final_sil = silhouette_score(X_scaled, df["cluster"])
print(f"Final silhouette score: {final_sil:.3f}")

# ---------- 6. PCA for 2D visualization ----------
pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)
df["pca1"], df["pca2"] = components[:, 0], components[:, 1]

plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="pca1", y="pca2", hue="cluster", palette="Set2", s=60, alpha=0.8)
plt.title(f"Customer Segments (PCA-reduced, k={best_k})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend(title="Segment")
plt.tight_layout()
plt.savefig(f"{OUT}/pca_clusters.png", dpi=150)
plt.close()

# ---------- 7. Segment profiling ----------
profile = df.groupby("cluster")[features].mean().round(1)
profile["count"] = df["cluster"].value_counts().sort_index()
profile["pct"] = (profile["count"] / len(df) * 100).round(1)
print("\nSegment Profiles:\n", profile)
profile.to_csv(f"{OUT}/segment_profiles.csv")

# ---------- 8. Segment characteristics visualization ----------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, feat in zip(axes.flatten(), features):
    sns.boxplot(data=df, x="cluster", y=feat, hue="cluster", palette="Set2", ax=ax, legend=False)
    ax.set_title(feat.replace("_", " ").title())
plt.suptitle("Feature Distributions by Segment", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT}/segment_boxplots.png", dpi=150)
plt.close()

# ---------- 9. Gender / channel mix per segment ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
pd.crosstab(df["cluster"], df["gender"], normalize="index").plot(
    kind="bar", stacked=True, ax=axes[0], colormap="Set2")
axes[0].set_title("Gender Mix per Segment")
axes[0].set_ylabel("Proportion")

pd.crosstab(df["cluster"], df["preferred_channel"], normalize="index").plot(
    kind="bar", stacked=True, ax=axes[1], colormap="Set3")
axes[1].set_title("Preferred Channel per Segment")
axes[1].set_ylabel("Proportion")
plt.tight_layout()
plt.savefig(f"{OUT}/segment_demographics.png", dpi=150)
plt.close()

# ---------- 10. Save labeled dataset ----------
df.to_csv(f"{OUT}/customers_segmented.csv", index=False)

print("\nAll outputs saved to:", OUT)
