import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("🛍️ Customer Segmentation with K-Means")
st.markdown("This app performs customer segmentation using the **Mall Customers** dataset.")

@st.cache_data
def load_data():
    # Load from data/ subfolder (adjust if needed)
    return pd.read_csv("data/Mall_Customers.csv")

@st.cache_data
def run_kmeans(data, n_clusters):
    X = data[['Annual Income (k$)', 'Spending Score (1-100)']]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    data['Cluster'] = kmeans.fit_predict(X_scaled)
    return data, X_scaled

try:
    df = load_data()
    
    # Sidebar for user input
    st.sidebar.header("Parameters")
    n_clusters = st.sidebar.slider("Select number of clusters (k)", 2, 8, 5)
    
    # Run clustering
    df_clustered, X_scaled = run_kmeans(df.copy(), n_clusters)
    
    # ------------------- Figure 1: Age Distribution -------------------
    st.subheader("📊 Age Distribution")
    fig1, ax1 = plt.subplots()
    sns.histplot(df['Age'], bins=20, kde=True, ax=ax1)
    ax1.set_title('Age Distribution')
    st.pyplot(fig1)
    
    # ------------------- Figure 2: Income vs Spending (unclustered) -------------------
    st.subheader("💰 Income vs Spending Score (Before Clustering)")
    fig2, ax2 = plt.subplots()
    ax2.scatter(df['Annual Income (k$)'], df['Spending Score (1-100)'])
    ax2.set_xlabel('Annual Income (k$)')
    ax2.set_ylabel('Spending Score (1-100)')
    ax2.set_title('Income vs Spending Score')
    st.pyplot(fig2)
    
    # ------------------- Figure 3: Elbow Method -------------------
    st.subheader("📉 Elbow Method for Optimal Clusters")
    wcss = []
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    fig3, ax3 = plt.subplots()
    ax3.plot(range(1, 11), wcss, marker='o')
    ax3.set_title('Elbow Method')
    ax3.set_xlabel('Number of Clusters')
    ax3.set_ylabel('WCSS')
    st.pyplot(fig3)
    
    # ------------------- Figure 4: Customer Segments (clustered) -------------------
    st.subheader("🎨 Customer Segments (After Clustering)")
    fig4, ax4 = plt.subplots()
    scatter = ax4.scatter(df_clustered['Annual Income (k$)'], 
                          df_clustered['Spending Score (1-100)'],
                          c=df_clustered['Cluster'], cmap='viridis', s=100)
    ax4.set_xlabel('Annual Income (k$)')
    ax4.set_ylabel('Spending Score (1-100)')
    ax4.set_title('Customer Segments')
    plt.colorbar(scatter, label='Cluster')
    st.pyplot(fig4)
    
    # ------------------- Cluster Summary Table -------------------
    st.subheader("📋 Cluster Summary (Mean Values)")
    cluster_summary = df_clustered.groupby('Cluster')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
    st.dataframe(cluster_summary.style.highlight_max(axis=0))
    
    # ------------------- Download Button -------------------
    csv = df_clustered.to_csv(index=False).encode('utf-8')
    st.download_button("💾 Download Segmented Customer Data (CSV)", 
                       data=csv, 
                       file_name='segmented_customers.csv', 
                       mime='text/csv')
    
    st.success("Segmentation complete! Adjust the slider in the sidebar to change the number of clusters.")

except FileNotFoundError:
    st.error("Mall_Customers.csv not found. Please ensure the file exists at 'data/Mall_Customers.csv' (or change the path in the code).")
