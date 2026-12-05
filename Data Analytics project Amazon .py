import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("amazon.csv")
df.head()

print("number of rows:", df.shape[0])
print("number of columns:", df.shape[1])

df.info()

df.describe(include="all")

df.isnull().sum()

df_clean = df.copy()
print("Dataset copied successfully!")

print("Misssing values in each column:")
print(df.isnull().sum())

missing_data = df_clean[df_clean['rating_count'].isnull()]
print(missing_data[['product_name','rating','rating_count']])

duplicate_count = df_clean.duplicated().sum()
print("Total duplicate records:", duplicate_count)

df_clean = df_clean.drop_duplicates()
print("Duplicate removed successfully!")

print("Dataset shape after removing Duplocates:",df_clean.shape)

print(df_clean[['discounted_price', 'actual_price']].head())

df_clean['discounted_price'] = (
    df_clean['discounted_price']
    .astype(str)
    .str.replace(r'[₹,]', '', regex=True)
    .str.strip()
)

df_clean['actual_price'] = (
    df_clean['actual_price']
    .astype(str)
    .str.replace(r'[₹,]', '', regex=True)
    .str.strip()
)


df_clean['discounted_price'] = pd.to_numeric(
    df_clean['discounted_price'], errors='coerce'
)

df_clean['actual_price'] = pd.to_numeric(
    df_clean['actual_price'], errors='coerce'
)

print("Price conversion completed!")

print(df_clean[['discounted_price', 'actual_price']].head(10))

print(df_clean[['discounted_price', 'actual_price']].dtypes)


df_clean['discount_percentage'] = (
    df_clean['discount_percentage']
    .astype(str)
    .str.replace('%', '', regex=False)
    .str.strip()
)

print("Percentage symbols removed successfully!")


df_clean['discount_percentage'] = pd.to_numeric(
    df_clean['discount_percentage'],
    errors='coerce'
)

print("Discount percentage converted successfully!")


print(df_clean['discount_percentage'].head(10))

print(df_clean['discount_percentage'].dtype)


print("Rating values:")
print(df_clean['rating'].unique())

print("\nRating count values:")
print(df_clean['rating_count'].head(10))

df_clean['rating'] = df_clean['rating'].replace('|', np.nan)


df_clean['rating'] = pd.to_numeric(
    df_clean['rating'],
    errors='coerce'
)

print("Rating column cleaned successfully!")

df_clean['rating_count'] = (
    df_clean['rating_count']
    .astype(str)
    .str.replace(',', '', regex=False)
    .str.strip()
)


df_clean['rating_count'] = pd.to_numeric(
    df_clean['rating_count'],
    errors='coerce'
)

print("Rating count cleaned successfully!")

print(df_clean[['rating', 'rating_count']].head(10))

print(df_clean[['rating', 'rating_count']].dtypes)


print(df_clean[['rating', 'rating_count']].isnull().sum())


median_rating_count = df_clean['rating_count'].median()

print("Median Rating Count:", median_rating_count)


df_clean['rating_count'] = df_clean['rating_count'].fillna(
    median_rating_count
)

print("Missing values filled successfully!")

print("Missing values after cleaning:")

print(df_clean.isnull().sum())

df_clean['rating_count'] = df_clean['rating_count'].astype(int)

print(df_clean['rating_count'].dtype)


df_clean['price_difference'] = (
    df_clean['actual_price'] -
    df_clean['discounted_price']
)

print("Price difference column created!")


df_clean['savings_percentage'] = (
    df_clean['price_difference'] /
    df_clean['actual_price']
) * 100

print("Savings percentage column created!")


print(df_clean[[
    'product_name',
    'actual_price',
    'discounted_price',
    'price_difference',
    'savings_percentage'
]].head(10))


print("Total Columns:", df_clean.shape[1])

print(df_clean.columns)

print("Missing Values:")
print(df_clean.isnull().sum())

print("Duplicate Records:", df_clean.duplicated().sum())

print("Final Dataset Information:")
print(df_clean.info())

print("Negative Price Differences:")

print((df_clean['price_difference'] < 0).sum())


df_clean.to_csv("amazon_cleaned.csv", index=False)

print("Cleaned Amazon dataset saved successfully!")

print("STATISTICAL SUMMARY")

print(df_clean.describe())

average_price = df_clean['discounted_price'].mean()

print("Average Discounted Price:", average_price)


highest_price = df_clean['discounted_price'].max()

print("Highest Discounted Price:", highest_price)


lowest_price = df_clean['discounted_price'].min()

print("Lowest Discounted Price:", lowest_price)


average_rating = df_clean['rating'].mean()

print("Average Product Rating:", average_rating)


average_discount = df_clean['discount_percentage'].mean()

print("Average Discount Percentage:", average_discount)


print("CATEGORY-WISE PRODUCT COUNT")

category_count = df_clean['category'].value_counts()

print(category_count)

top_categories = df_clean['category'].value_counts().head(10)

print("TOP 10 PRODUCT CATEGORIES")

print(top_categories)

highest_category = df_clean['category'].value_counts().idxmax()

print("Category with highest products:", highest_category)

unique_categories = df_clean['category'].nunique()

print("Total Unique Categories:", unique_categories)

lowest_category = df_clean['category'].value_counts().idxmin()

print("Category with fewest products:", lowest_category)

df_clean['main_category'] = (
    df_clean['category'].str.split('|').str[0]
)

print("Main category created successfully!")

main_category_count = df_clean['main_category'].value_counts()

print("MAIN CATEGORY-WISE PRODUCT COUNT")

print(main_category_count)

top_main_categories = main_category_count.head(10)

print("TOP 10 MAIN CATEGORIES")

print(top_main_categories)

highest_main_category = main_category_count.idxmax()

print("Highest Main Category:", highest_main_category)

unique_main_categories = df_clean['main_category'].nunique()

print("Total Main Categories:", unique_main_categories)


plt.figure(figsize=(12, 6))

main_category_count.plot(kind='bar')

plt.title("Amazon Products by Main Category")

plt.xlabel("Product Category")

plt.ylabel("Number of Products")

plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.show()



print("AVERAGE PRICE BY CATEGORY")

category_avg_price = df_clean.groupby(
    'main_category'
)['discounted_price'].mean()

print(category_avg_price)


category_avg_price = category_avg_price.sort_values(
    ascending=False
)

print("CATEGORY PRICE RANKING")

print(category_avg_price)

# Most expensive category

expensive_category = category_avg_price.idxmax()

print("Most Expensive Category:", expensive_category)

print("Average Price:", category_avg_price.max())

# Cheapest category

cheapest_category = category_avg_price.idxmin()

print("Cheapest Category:", cheapest_category)

print("Average Price:", category_avg_price.min())

# Category average price visualization

plt.figure(figsize=(12, 6))

category_avg_price.plot(kind='bar')

plt.title("Average Discounted Price by Category")

plt.xlabel("Product Category")

plt.ylabel("Average Discounted Price")

plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.show()


top_expensive_products = df_clean.sort_values(
    by='discounted_price',
    ascending=False
).head(10)

print("TOP 10 MOST EXPENSIVE PRODUCTS")

print(top_expensive_products[
    ['product_name', 'main_category', 'discounted_price']
])


# GROUPBY ANALYSIS

category_price_analysis = df_clean.groupby(
    'main_category'
)['discounted_price'].mean()

category_price_analysis = category_price_analysis.sort_values(
    ascending=False
)

print("AVERAGE DISCOUNTED PRICE BY MAIN CATEGORY")

print(category_price_analysis)

# Highest average price category
highest_category = category_price_analysis.idxmax()

print("Highest Average Price Category:", highest_category)

# Lowest average price category
lowest_category = category_price_analysis.idxmin()

print("Lowest Average Price Category:", lowest_category)


# RATING ANALYSIS

highest_rated_products = df_clean.sort_values(
    by='rating',
    ascending=False
).head(10)

print("TOP 10 HIGHEST RATED PRODUCTS")

print(highest_rated_products[
    ['product_name', 'rating', 'rating_count']
])

average_rating = df_clean['rating'].mean()

print("Average Product Rating:", average_rating)


# MOST POPULAR PRODUCTS

popular_products = df_clean.sort_values(
    by='rating_count',
    ascending=False
).head(10)

print("TOP 10 MOST POPULAR PRODUCTS")

print(popular_products[
    ['product_name', 'rating', 'rating_count']
])


# CORRELATION ANALYSIS

correlation_matrix = df_clean.corr(numeric_only=True)

print("CORRELATION MATRIX")

print(correlation_matrix)


# CORRELATION HEATMAP

import matplotlib.pyplot as plt

correlation_matrix = df_clean.corr(numeric_only=True)

plt.figure(figsize=(10, 7))

plt.imshow(correlation_matrix, cmap='coolwarm', interpolation='nearest')

plt.colorbar()

plt.xticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns, rotation=90)

plt.yticks(range(len(correlation_matrix.columns)),
           correlation_matrix.columns)

plt.title("Amazon Product Correlation Heatmap")

plt.tight_layout()
plt.show()




# DISCOUNT VS PRODUCT RATING

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.scatter(
    df_clean['discount_percentage'],
    df_clean['rating'],
    alpha=0.5
)

plt.title("Discount Percentage vs Product Rating")

plt.xlabel("Discount Percentage")

plt.ylabel("Product Rating")

plt.grid(True)
plt.show()



# Calculate average discount
average_discount = df_clean['discount_percentage'].mean()

print("Average Discount Percentage:", average_discount)

# Discount Percentage vs Product Rating

plt.figure(figsize=(8, 5))

plt.scatter(
    df_clean['discount_percentage'],
    df_clean['rating']
)

plt.title('Discount Percentage vs Product Rating')

plt.xlabel('Discount Percentage')

plt.ylabel('Product Rating')
plt.show()



# Calculate Average Discount

average_discount = df_clean['discount_percentage'].mean()

print("Average Discount Percentage:", average_discount)

# Average Discount by Category

category_discount = df_clean.groupby('main_category')['discount_percentage'].mean()

print(category_discount.sort_values(ascending=False))

# Top 10 Categories by Average Discount

top_discount = category_discount.sort_values(ascending=False).head(10)

print(top_discount)

# Top 10 Categories Average Discount Chart

plt.figure(figsize=(10, 6))

top_discount.plot(kind='bar')

plt.title('Top 10 Categories by Average Discount')

plt.xlabel('Product Category')

plt.ylabel('Average Discount Percentage')

plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# Discount Percentage Distribution

plt.figure(figsize=(8, 5))

plt.hist(df_clean['discount_percentage'], bins=10)

plt.title('Distribution of Discount Percentage')

plt.xlabel('Discount Percentage')

plt.ylabel('Number of Products')

plt.show()

# Product Price Distribution

plt.figure(figsize=(8, 5))

plt.hist(df_clean['discounted_price'], bins=10)

plt.title('Distribution of Product Prices')

plt.xlabel('Discounted Price')

plt.ylabel('Number of Products')
plt.show()



# Top 10 Most Expensive Products

expensive_products = df_clean.sort_values(
    by='discounted_price',
    ascending=False
).head(10)

print(expensive_products[['product_name', 'discounted_price']])

# Top 10 Most Expensive Products Chart

plt.figure(figsize=(10, 6))

plt.bar(
    expensive_products['product_name'],
    expensive_products['discounted_price']
)

plt.title('Top 10 Most Expensive Amazon Products')

plt.xlabel('Product Name')

plt.ylabel('Discounted Price')

plt.xticks(rotation=90)

plt.tight_layout()

plt.show()
# Top 10 Cheapest Products

cheapest_products = df_clean.sort_values(
    by='discounted_price',
    ascending=True
).head(10)

print(cheapest_products[['product_name', 'discounted_price']])

# Top 10 Cheapest Products Chart

plt.figure(figsize=(10, 6))

plt.bar(
    cheapest_products['product_name'],
    cheapest_products['discounted_price']
)

plt.title('Top 10 Cheapest Amazon Products')

plt.xlabel('Product Name')

plt.ylabel('Discounted Price')

plt.xticks(rotation=90)

plt.tight_layout()
plt.show()


# Average Product Rating by Category

category_rating = df_clean.groupby('main_category')['rating'].mean()

print(category_rating.sort_values(ascending=False))

# Top 10 Categories by Average Rating

top_rating = category_rating.sort_values(
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

top_rating.plot(kind='bar')

plt.title('Top 10 Categories by Average Rating')

plt.xlabel('Product Category')

plt.ylabel('Average Rating')

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

# Product Rating Distribution

plt.figure(figsize=(8, 5))

plt.hist(df_clean['rating'], bins=10)

plt.title('Distribution of Product Ratings')

plt.xlabel('Product Rating')

plt.ylabel('Number of Products')
plt.show()



# Top 10 Most Reviewed Products

most_reviewed = df_clean.sort_values(
    by='rating_count',
    ascending=False
).head(10)

print(most_reviewed[['product_name', 'rating_count']])
# Top 10 Most Reviewed Products Chart

plt.figure(figsize=(10, 6))

plt.bar(
    most_reviewed['product_name'],
    most_reviewed['rating_count']
)

plt.title('Top 10 Most Reviewed Amazon Products')

plt.xlabel('Product Name')

plt.ylabel('Number of Reviews')

plt.xticks(rotation=90)

plt.tight_layout()
plt.show()


# Amazon E-commerce Business Insights

print("AMAZON BUSINESS INSIGHTS")

# 1. Category with highest average discount
print("Highest Discount Category:", top_discount.index[0])

# 2. Category with highest average rating
print("Highest Rated Category:", category_rating.idxmax())

# 3. Most reviewed product
print("Most Reviewed Product:", most_reviewed.iloc[0]['product_name'])

# 4. Most expensive product
print("Most Expensive Product:", expensive_products.iloc[0]['product_name'])

# 5. Cheapest product
print("Cheapest Product:", cheapest_products.iloc[0]['product_name'])

# 6. Relationship between discount and rating
correlation = df_clean['discount_percentage'].corr(df_clean['rating'])

print("Discount and Rating Correlation:", correlation)

# Final Amazon Analytics Summary

print("\n===== AMAZON ANALYTICS SUMMARY =====")

print("\n1. Average Discount:")
print(df_clean['discount_percentage'].mean())

print("\n2. Average Product Rating:")
print(df_clean['rating'].mean())

print("\n3. Total Products:")
print(df_clean['product_name'].nunique())

print("\n4. Total Categories:")
print(df_clean['main_category'].nunique())

print("\n5. Total Customer Ratings:")
print(df_clean['rating_count'].sum())

print("\n6. Average Product Price:")
print(df_clean['discounted_price'].mean())

print("\n===== ANALYSIS COMPLETED =====")

# Export Cleaned Amazon Dataset

df_clean.to_excel(
    'Amazon_Cleaned_Dataset.xlsx',
    index=False
)

print("Cleaned dataset exported successfully!")

# Save Discount vs Rating Chart

import os
import matplotlib.pyplot as plt

# Create folder automatically
os.makedirs("Amazon_Charts", exist_ok=True)

# Create scatter plot
plt.figure(figsize=(8, 5))

plt.scatter(
    df_clean['discount_percentage'],
    df_clean['rating']
)

plt.title('Discount Percentage vs Product Rating')
plt.xlabel('Discount Percentage')
plt.ylabel('Product Rating')

# Save chart
plt.savefig(
    "Amazon_Charts/discount_vs_rating.png",
    dpi=300,
    bbox_inches='tight'
)

# Display chart
plt.show()

print("Chart saved successfully!")

# Save Correlation Heatmap

import os

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(8, 6))

correlation = df_clean.select_dtypes(include='number').corr()

plt.imshow(correlation, cmap='coolwarm')

plt.colorbar()

plt.title('Amazon Product Correlation Heatmap')

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=90)

plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/correlation_heatmap.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Correlation Heatmap saved successfully!")

# Save Discount Distribution Chart

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(8, 5))

plt.hist(df_clean['discount_percentage'], bins=10)

plt.title('Distribution of Discount Percentage')
plt.xlabel('Discount Percentage')
plt.ylabel('Number of Products')

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/discount_distribution.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Discount Distribution Chart saved successfully!")

# Save Top 10 Most Expensive Products Chart

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(10, 6))

plt.bar(
    expensive_products['product_name'],
    expensive_products['discounted_price']
)

plt.title('Top 10 Most Expensive Amazon Products')
plt.xlabel('Product Name')
plt.ylabel('Discounted Price')

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/most_expensive_products.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Most Expensive Products Chart saved successfully!")

# Save Top 10 Cheapest Products Chart

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(10, 6))

plt.bar(
    cheapest_products['product_name'],
    cheapest_products['discounted_price']
)

plt.title('Top 10 Cheapest Amazon Products')
plt.xlabel('Product Name')
plt.ylabel('Discounted Price')

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/cheapest_products.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Cheapest Products Chart saved successfully!")

# Save Top 10 Categories by Average Discount

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(10, 6))

top_discount.plot(kind='bar')

plt.title('Top 10 Categories by Average Discount')
plt.xlabel('Product Category')
plt.ylabel('Average Discount Percentage')

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/top_discount_categories.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Top Discount Categories Chart saved successfully!")

# Save Top 10 Categories by Average Rating

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(10, 6))

top_rating.plot(kind='bar')

plt.title('Top 10 Categories by Average Rating')
plt.xlabel('Product Category')
plt.ylabel('Average Rating')

plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/top_rating_categories.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Top Rating Categories Chart saved successfully!")

# Save Product Rating Distribution Chart

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(8, 5))

plt.hist(df_clean['rating'], bins=10)

plt.title('Distribution of Product Ratings')
plt.xlabel('Product Rating')
plt.ylabel('Number of Products')

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/rating_distribution.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Rating Distribution Chart saved successfully!")
# Save Top 10 Most Reviewed Products Chart

import os
import matplotlib.pyplot as plt

os.makedirs("Amazon_Charts", exist_ok=True)

plt.figure(figsize=(10, 6))

plt.bar(
    most_reviewed['product_name'],
    most_reviewed['rating_count']
)

plt.title('Top 10 Most Reviewed Amazon Products')
plt.xlabel('Product Name')
plt.ylabel('Number of Reviews')

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    "Amazon_Charts/most_reviewed_products.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Most Reviewed Products Chart saved successfully!")
