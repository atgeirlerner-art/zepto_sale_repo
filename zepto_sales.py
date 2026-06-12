import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("C:\\Users\\atgeir.lerner\\Downloads\\archive (12)\\zepto_sales_dataset.csv")
#========================
#    basic information
# =======================

print("shape",df.shape)
print("\ndata type:")
print(df.dtypes)

print("\n missing values:")
print(df.isnull().sum())

print("\n summery statistics:")
print(df.describe())

# ----------------------------
# revenue analysis
# ----------------------------

# 10 top product buy revenue
top_product = (
    df.groupby('Product Name')['Total Revenue']
      .sum()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(10,5))
sns.barplot(x=top_product.values, y=top_product.index)

plt.title('Top 10 Product by Revenue')
plt.xlabel('Revenue')
plt.ylabel('Product Name')

plt.show()
# -----------------------
# revenue by catogery
# -----------------------
category_re = (
    df.groupby('Category')['Total Revenue']
      .sum()
      .sort_values(ascending=False)
)

plt.figure(figsize=(8,5))
sns.barplot(x=category_re.values, y=category_re.index)

plt.title('Revenue by Category')
plt.xlabel('Revenue')
plt.ylabel('Category')
plt.show()


# -----------------------------
# 3. Orders Analysis
# -----------------------------

city_orders = df.groupby('City')['Orders'].sum().sort_values(ascending=False)

plt.figure(figsize=(10,5))
sns.barplot(x=city_orders.values, y=city_orders.index)
plt.title("Orders by City")
plt.show()

# -----------------------------
# 4. Discount Analysis
# -----------------------------

plt.figure(figsize=(8,5))
sns.histplot(df['Discount'], bins=20, kde=True)
plt.title("Discount Distribution")
plt.show()

# Correlation between discount and orders
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='Discount', y='Orders')
plt.title("Discount vs Orders")
plt.show()

print("Correlation (Discount vs Orders):")
print(df['Discount'].corr(df['Orders']))

# -----------------------------
# 5. Influencer Impact
# -----------------------------

influencer_analysis = df.groupby('Influencer Active')[['Orders','Total Revenue']].mean()

print("\nInfluencer Impact:")
print(influencer_analysis)

plt.figure(figsize=(6,4))
sns.barplot(data=df, x='Influencer Active', y='Total Revenue')
plt.title("Revenue with/without Influencer")
plt.show()

# -----------------------------
# 6. Price Analysis
# -----------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(
    data=df,
    x='Current Price',
    y='Total Revenue',
    hue='Category'
)
plt.title("Price vs Revenue")
plt.show()

# Revenue per order
df['Revenue Per Order'] = df['Total Revenue'] / df['Orders']

print("\nTop Revenue Per Order Products:")
print(
    df.groupby('Product Name')['Revenue Per Order']
      .mean()
      .sort_values(ascending=False)
      .head(10)
)

# -----------------------------
# 7. Category Performance
# -----------------------------

category_metrics = (
    df.groupby('Category')
    .agg({
        'Orders':'sum',
        'Total Revenue':'sum',
        'Discount':'mean'
    })
    .sort_values('Total Revenue', ascending=False)
)

print("\nCategory Performance:")
print(category_metrics)

# -----------------------------
# 8. City Performance
# -----------------------------

city_metrics = (
    df.groupby('City')
    .agg({
        'Orders':'sum',
        'Total Revenue':'sum'
    })
    .sort_values('Total Revenue', ascending=False)
)

print("\nCity Performance:")
print(city_metrics)

# -----------------------------
# 9. Correlation Heatmap
# -----------------------------

numeric_cols = [
    'Original Price',
    'Current Price',
    'Discount',
    'Orders',
    'Total Revenue'
]

plt.figure(figsize=(8,6))
sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap='coolwarm'
)
plt.title("Correlation Matrix")
plt.show()

# -----------------------------
# 10. Business Insights
# -----------------------------

print("\n===== BUSINESS INSIGHTS =====")

print(
    f"Highest Revenue Category: "
    f"{category_metrics['Total Revenue'].idxmax()}"
)

print(
    f"Highest Revenue City: "
    f"{city_metrics['Total Revenue'].idxmax()}"
)

print(
    f"Top Product: "
    f"{top_product.index[0]}"
)

print(
    f"Average Discount: "
    f"{df['Discount'].mean():.2f}%"
)
