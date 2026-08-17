# Customer Segmentation Analysis

Segmenting customers into behavior- and demographic-based groups using K-Means clustering, to enable targeted marketing and personalized customer engagement.

## Project Overview

Retailers and e-commerce businesses can't treat every customer the same. This project clusters customers based on their **demographics** (age, income) and **behavior** (spending score, purchase frequency, order value, tenure) to uncover distinct, actionable customer segments.

**Tech stack:** Python, pandas, scikit-learn, matplotlib, seaborn

## Dataset

The dataset (`data/customers.csv`, 600 records) contains:

| Column | Description |
|---|---|
| `customer_id` | Unique customer identifier |
| `age` | Customer age |
| `gender` | Male / Female |
| `annual_income` | Annual income (USD) |
| `spending_score` | Score (1–100) assigned based on spending behavior |
| `purchase_frequency` | Number of purchases in the observed period |
| `avg_order_value` | Average value per order (USD) |
| `tenure_months` | Months since customer acquisition |
| `preferred_channel` | Online / In-store / Both |

> **Note:** This dataset is synthetically generated (`src/generate_data.py`) to reflect realistic retail customer patterns, since no company dataset was provided. The generation logic builds in four latent behavioral archetypes so the clustering has genuine structure to recover — the same pipeline works unchanged on a real CSV; just point it at your file and keep the column names consistent (or edit the `features` list in `src/segmentation.py`).

## Methodology

1. **EDA** — distribution and correlation analysis of all features
2. **Feature scaling** — `StandardScaler`, since K-Means is distance-based
3. **Optimal k selection** — elbow method (inertia) + silhouette score across k=2–10
4. **K-Means clustering** — fit with k=4, chosen to balance statistical fit with business interpretability (silhouette score alone favored a coarser k=2 split, which is too broad to act on)
5. **PCA (2D)** — dimensionality reduction purely for visualizing cluster separation
6. **Segment profiling** — mean feature values, size, and demographic mix per cluster

## Results

**Silhouette score: 0.32** (k=4) — reasonable, well-separated clustering for 6 mixed-scale features.

| Segment | Label | Key traits | Suggested strategy |
|---|---|---|---|
| 0 | Young Trendy Spenders | Young, moderate income, high spending score, short tenure | Social-led promos, loyalty onboarding |
| 1 | Premium Loyalists | Older, high income, high spending, long tenure | VIP perks, early access, referral programs |
| 2 | Price-Sensitive Regulars | Older, lower income, low spending score | Discounts, bundle deals, value messaging |
| 3 | Occasional Browsers | Mixed age, moderate income, low-to-mid engagement | Re-engagement campaigns, personalized recommendations |

See `outputs/segment_profiles.csv` for exact numbers, and the charts below for the full picture.

### Visualizations

**Customer segments (PCA-reduced)**
![PCA Clusters](outputs/pca_clusters.png)

**Choosing k: elbow method & silhouette score**
![Elbow and Silhouette](outputs/elbow_silhouette.png)

**Feature distributions per segment**
![Segment Boxplots](outputs/segment_boxplots.png)

**Demographic mix per segment**
![Segment Demographics](outputs/segment_demographics.png)

**Feature correlations**
![Correlation Heatmap](outputs/correlation_heatmap.png)

## Project Structure

```
customer-segmentation/
├── data/
│   └── customers.csv              # Raw dataset
├── notebooks/
│   └── customer_segmentation.ipynb  # Full interactive analysis, step by step
├── outputs/
│   ├── customers_segmented.csv    # Original data + assigned cluster labels
│   ├── segment_profiles.csv       # Mean feature values per segment
│   └── *.png                      # All generated charts
├── src/
│   ├── generate_data.py           # Synthetic dataset generator
│   └── segmentation.py            # End-to-end clustering pipeline (script form)
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone <this-repo-url>
cd customer-segmentation
pip install -r requirements.txt

# Regenerate the dataset (optional, already included in data/)
python src/generate_data.py

# Run the full pipeline
python src/segmentation.py

# Or explore interactively
jupyter notebook notebooks/customer_segmentation.ipynb
```

## Key Takeaways

- K-Means with standardized features cleanly separated customers into 4 interpretable segments.
- The elbow method and silhouette score gave a starting point, but final k selection still needed a business-interpretability judgment call — not just the statistical optimum.
- Premium Loyalists (~18% of customers) drive disproportionate value and are the clearest candidate for retention-focused investment.
- This pipeline generalizes directly to real transaction/CRM data — swap the CSV and re-run.

## Future Improvements

- Try alternative algorithms (DBSCAN, Gaussian Mixture Models) and compare cluster quality
- Add RFM (Recency, Frequency, Monetary) analysis as an additional segmentation lens
- Build a Power BI / Tableau dashboard for non-technical stakeholders
- Deploy as a simple Streamlit app for interactive segment exploration
