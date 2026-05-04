import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# ── 1. Generate realistic sample dataset ──────────────────────────────────────
np.random.seed(42)
n = 500

categories   = ["Electronics", "Clothing", "Groceries", "Sports", "Books"]
regions      = ["North", "South", "East", "West"]
payment_mode = ["Online", "Cash", "Card"]

data = {
    "Order_ID":      [f"ORD{1000+i}" for i in range(n)],
    "Date":          pd.date_range("2023-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
    "Category":      np.random.choice(categories, n),
    "Region":        np.random.choice(regions, n),
    "Units_Sold":    np.random.randint(1, 50, n),
    "Unit_Price":    np.round(np.random.uniform(10, 500, n), 2),
    "Discount_Pct":  np.random.choice([0, 5, 10, 15, 20], n),
    "Payment_Mode":  np.random.choice(payment_mode, n),
    "Customer_Age":  np.random.randint(18, 70, n),
}

df = pd.DataFrame(data)
df["Revenue"]  = df["Units_Sold"] * df["Unit_Price"]
df["Discount"] = df["Revenue"] * df["Discount_Pct"] / 100
df["Net_Revenue"] = df["Revenue"] - df["Discount"]
df["Date"] = pd.to_datetime(df["Date"])
df["Month"] = df["Date"].dt.strftime("%b")
df["Month_Num"] = df["Date"].dt.month

df.to_csv("outputs/sales_data.csv", index=False)
print("✅ Dataset created: outputs/sales_data.csv")

# ── 2. Basic EDA ───────────────────────────────────────────────────────────────
print("\n── Dataset Overview ──")
print(df.shape)
print(df.dtypes)
print("\n── Null Values ──")
print(df.isnull().sum())
print("\n── Summary Statistics ──")
print(df[["Revenue","Net_Revenue","Units_Sold","Discount_Pct"]].describe().round(2))

# ── 3. Visualisations ─────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
colors = ["#2EC4B6","#E71D36","#FF9F1C","#011627","#FDFFFC"]

# Fig 1 – Revenue by Category
fig, ax = plt.subplots(figsize=(9,5))
cat_rev = df.groupby("Category")["Net_Revenue"].sum().sort_values(ascending=False)
bars = ax.bar(cat_rev.index, cat_rev.values, color=colors, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, cat_rev.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+500,
            f"₹{val:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_title("Net Revenue by Category", fontsize=14, fontweight="bold", pad=12)
ax.set_ylabel("Net Revenue (₹)")
ax.set_xlabel("Category")
plt.tight_layout()
plt.savefig("outputs/01_revenue_by_category.png", dpi=150)
plt.close()
print("✅ Chart 1 saved")

# Fig 2 – Monthly Revenue Trend
monthly = df.groupby("Month_Num")["Net_Revenue"].sum().reset_index()
month_labels = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
monthly["Month_Label"] = monthly["Month_Num"].map(month_labels)
monthly = monthly.sort_values("Month_Num")

fig, ax = plt.subplots(figsize=(11,5))
ax.plot(monthly["Month_Label"], monthly["Net_Revenue"],
        marker="o", linewidth=2.5, color="#2EC4B6", markersize=8)
ax.fill_between(monthly["Month_Label"], monthly["Net_Revenue"],
                alpha=0.15, color="#2EC4B6")
ax.set_title("Monthly Revenue Trend (2023)", fontsize=14, fontweight="bold")
ax.set_ylabel("Net Revenue (₹)")
plt.tight_layout()
plt.savefig("outputs/02_monthly_trend.png", dpi=150)
plt.close()
print("✅ Chart 2 saved")

# Fig 3 – Region-wise Revenue (Pie)
fig, ax = plt.subplots(figsize=(7,7))
reg_rev = df.groupby("Region")["Net_Revenue"].sum()
wedges, texts, autotexts = ax.pie(
    reg_rev, labels=reg_rev.index, autopct="%1.1f%%",
    colors=colors, startangle=140,
    wedgeprops={"edgecolor":"white","linewidth":2})
for at in autotexts:
    at.set_fontsize(11); at.set_fontweight("bold")
ax.set_title("Revenue Distribution by Region", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/03_region_pie.png", dpi=150)
plt.close()
print("✅ Chart 3 saved")

# Fig 4 – Heatmap: Category vs Region
pivot = df.pivot_table(values="Net_Revenue", index="Category",
                       columns="Region", aggfunc="sum")
fig, ax = plt.subplots(figsize=(9,5))
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax,
            linewidths=0.5, cbar_kws={"label":"Net Revenue (₹)"})
ax.set_title("Category × Region Revenue Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/04_heatmap.png", dpi=150)
plt.close()
print("✅ Chart 4 saved")

# Fig 5 – Payment Mode Distribution
fig, ax = plt.subplots(figsize=(8,5))
pay_counts = df["Payment_Mode"].value_counts()
ax.bar(pay_counts.index, pay_counts.values,
       color=["#2EC4B6","#E71D36","#FF9F1C"], edgecolor="white", linewidth=0.8)
ax.set_title("Orders by Payment Mode", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Orders")
plt.tight_layout()
plt.savefig("outputs/05_payment_mode.png", dpi=150)
plt.close()
print("✅ Chart 5 saved")

# ── 4. Key Insights ────────────────────────────────────────────────────────────
print("\n── KEY INSIGHTS ──────────────────────────────────────")
print(f"Total Orders      : {len(df)}")
print(f"Total Revenue     : ₹{df['Revenue'].sum():,.2f}")
print(f"Total Net Revenue : ₹{df['Net_Revenue'].sum():,.2f}")
print(f"Avg Order Value   : ₹{df['Net_Revenue'].mean():,.2f}")
print(f"Top Category      : {cat_rev.idxmax()} (₹{cat_rev.max():,.2f})")
print(f"Top Region        : {df.groupby('Region')['Net_Revenue'].sum().idxmax()}")
print(f"Best Month        : {monthly.loc[monthly['Net_Revenue'].idxmax(),'Month_Label']}")
print("─────────────────────────────────────────────────────")
print("\n✅ All outputs saved in /outputs/ folder")
