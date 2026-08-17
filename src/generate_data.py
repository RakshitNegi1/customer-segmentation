"""
Generates a realistic synthetic customer dataset for segmentation.
Mimics a retail/e-commerce customer base with demographic and behavioral fields.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
n = 600

# Create 4 latent customer archetypes so clusters are meaningful, not random noise
segments = np.random.choice(
    ["budget_shopper", "premium_loyalist", "occasional_browser", "young_trendy"],
    size=n,
    p=[0.30, 0.20, 0.25, 0.25]
)

def make_row(seg):
    if seg == "budget_shopper":
        age = np.random.normal(42, 10)
        income = np.random.normal(35000, 7000)
        spending_score = np.random.normal(30, 10)
        purchase_freq = np.random.poisson(4)
        avg_order_value = np.random.normal(25, 8)
        tenure_months = np.random.randint(6, 60)
    elif seg == "premium_loyalist":
        age = np.random.normal(45, 12)
        income = np.random.normal(95000, 15000)
        spending_score = np.random.normal(80, 10)
        purchase_freq = np.random.poisson(12)
        avg_order_value = np.random.normal(120, 30)
        tenure_months = np.random.randint(24, 96)
    elif seg == "occasional_browser":
        age = np.random.normal(35, 9)
        income = np.random.normal(55000, 10000)
        spending_score = np.random.normal(40, 12)
        purchase_freq = np.random.poisson(2)
        avg_order_value = np.random.normal(40, 15)
        tenure_months = np.random.randint(1, 36)
    else:  # young_trendy
        age = np.random.normal(24, 4)
        income = np.random.normal(40000, 8000)
        spending_score = np.random.normal(70, 12)
        purchase_freq = np.random.poisson(8)
        avg_order_value = np.random.normal(55, 18)
        tenure_months = np.random.randint(1, 24)

    return age, income, spending_score, purchase_freq, avg_order_value, tenure_months

rows = [make_row(s) for s in segments]
df = pd.DataFrame(rows, columns=[
    "age", "annual_income", "spending_score",
    "purchase_frequency", "avg_order_value", "tenure_months"
])

df["age"] = df["age"].clip(18, 75).round().astype(int)
df["annual_income"] = df["annual_income"].clip(15000, 180000).round(0).astype(int)
df["spending_score"] = df["spending_score"].clip(1, 100).round().astype(int)
df["purchase_frequency"] = df["purchase_frequency"].clip(0, None).astype(int)
df["avg_order_value"] = df["avg_order_value"].clip(5, None).round(2)
df["tenure_months"] = df["tenure_months"].astype(int)

df["gender"] = np.random.choice(["Male", "Female"], size=n, p=[0.48, 0.52])
df["preferred_channel"] = np.random.choice(["Online", "In-store", "Both"], size=n, p=[0.45, 0.25, 0.30])
df["customer_id"] = [f"CUST{i+1000}" for i in range(n)]

df = df[["customer_id", "age", "gender", "annual_income", "spending_score",
         "purchase_frequency", "avg_order_value", "tenure_months", "preferred_channel"]]

import os
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "data"), exist_ok=True)
df.to_csv(os.path.join(os.path.dirname(__file__), "..", "data", "customers.csv"), index=False)
print(df.head())
print(f"\nShape: {df.shape}")
