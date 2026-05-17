# Import Libraries
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Fix: Robust Path Handling
# -----------------------------
# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Define the data directory and file path
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
FILE_PATH = os.path.join(DATA_DIR, "Mall_Customers.csv")

# Create data directory if it doesn't exist
os.makedirs(DATA_DIR, exist_ok=True)

# Check if the dataset file exists
if not os.path.exists(FILE_PATH):
    print(f"ERROR: Dataset not found at {FILE_PATH}")
    print("Please download 'Mall_Customers.csv' from:")
    print("https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial")
    print(f"and place it inside the '{DATA_DIR}' folder.")
    sys.exit(1)

# Load Dataset
df = pd.read_csv(FILE_PATH)

# Display first rows
print("First 5 rows of dataset:")
print(df.head())

# Dataset Info
print("\nDataset Info:")
print(df.info())

# Check Missing Values
print("\nMissing values per column:")
print(df.isnull().sum())

# -----------------------------
# Exploratory Data Analysis
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    data=df
)
plt.title('Income vs Spending Score')
plt.show()

# -----------------------------
# Feature Selection
# -----------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# Standardize Data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Elbow Method
# -----------------------------
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()

# -----------------------------
# K-Means Clustering
# -----------------------------
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add Cluster Labels
df['Cluster'] = clusters

print("\nFirst 5 rows with cluster labels:")
print(df.head())

# -----------------------------
# Cluster Visualization
# -----------------------------
plt.figure(figsize=(10,6))
sns.scatterplot(
    x='Annual Income (k$)',
    y='Spending Score (1-100)',
    hue='Cluster',
    palette='Set1',
    data=df,
    s=100
)
plt.title('Customer Segments')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.legend()
plt.show()

# -----------------------------
# Cluster Insights
# -----------------------------
cluster_summary = df.groupby('Cluster').mean(numeric_only=True)
print("\nCluster Summary (mean values):")
print(cluster_summary)

# Save Output to the same folder as the script (or a defined output folder)
output_path = os.path.join(SCRIPT_DIR, 'segmented_customers.csv')
df.to_csv(output_path, index=False)
print(f"\nCustomer segmentation completed successfully! Output saved to: {output_path}")
