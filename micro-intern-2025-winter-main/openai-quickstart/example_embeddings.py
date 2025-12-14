"""
Example: Generate embeddings for patent text using Azure OpenAI
"""

import os
import pandas as pd
from dotenv import load_dotenv
from openai import AzureOpenAI
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
from sklearn.preprocessing import normalize

# Load environment variables from the .env file
load_dotenv()

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

# Construct path to the CSV file relative to this script
csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents.csv")
df = pd.read_csv(csv_path)

# Extract abstract column as a list, handling potential missing values
patent_texts = df["abstract"].dropna().tolist()
titles = df["title"].dropna().tolist() 
df_clean = df.dropna(subset=['abstract'])
patent_texts = df_clean["abstract"].tolist()
titles = df_clean["title"].tolist()

print(f"Processing {len(patent_texts)} patents...")

print("Generating embeddings...")
    # Send all texts in one request
response = client.embeddings.create(
        input=patent_texts,
        model="text-embedding-3-small",
    )
embeddings = [item.embedding for item in response.data]

# Convert to numpy array for analysis
X = np.array(embeddings)
print(f"Embeddings shape: {X.shape}")

if len(X) > 0:
    from sklearn.preprocessing import normalize
    X_normalized = normalize(X)

    print("\n--- Clustering Analysis ---")
    
    # Fixed k for simple analysis, or loop
    k = 5
    print(f"\nRunning K-Means with k={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_normalized)
    
    # Metrics
    inertia = kmeans.inertia_
    sil_score = silhouette_score(X_normalized, labels)
    
    print(f"  Inertia: {inertia:.4f}")
    print(f"  Silhouette Score: {sil_score:.4f}")
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    cluster_counts = dict(zip(unique, counts))
    print(f"  Cluster sizes: {cluster_counts}")

    # Informative Analysis: Representative Patents
    print("\n--- Representative Patents per Cluster ---")
    # Find the point closest to each cluster center
    closest, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X_normalized)
    
    for cluster_id, idx in enumerate(closest):
        print(f"\nCluster {cluster_id} (Size: {cluster_counts[cluster_id]}):")
        print(f"  Representative Title: {titles[idx]}")
        print(f"  Abstract Snippet: {patent_texts[idx][:150]}...")

    print("\nAnalysis complete.")
else:
    print("No embeddings to analyze.")
