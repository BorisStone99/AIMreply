"""
Generate embeddings for patent text using Azure OpenAI with advanced filtering, clustering, and LLM summarization.
"""

import os
import re
import time
import warnings
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import AzureOpenAI
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min, calinski_harabasz_score
from sklearn.manifold import SpectralEmbedding
import hdbscan
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
import networkx as nx
import umap
import matplotlib.pyplot as plt
import seaborn as sns
from patent_utils import strip_tags, is_english

# Suppress FutureWarnings from sklearn/hdbscan
warnings.filterwarnings("ignore", category=FutureWarning)

# Set environment variables to avoid threadpoolctl error on some macOS environments
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_WARNINGS"] = "0"

# Load environment variables from the .env file
load_dotenv()

# Initialize Azure OpenAI client
client = AzureOpenAI(
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

# Configurable Competitors List (Parent -> Subsidiaries)
LLM_MODEL = "gpt-5.1"

# Configurable Competitors List (Parent -> Subsidiaries)
LLM_MODEL = "gpt-5.1"

def llm_translate(text):
    """Translates text to English using GPT-5.1."""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Optimisation: Skip if already English
    if is_english(text):
        return text

    try:
        # Debug: Print why we are translating
        print(f"    [Translating non-English text (len={len(text)})...]")
        
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful translator. Translate the following text to English. Return ONLY the translated text, no explanations."},
                {"role": "user", "content": text}
            ],
            temperature=0,
        )
        translated = response.choices[0].message.content.strip()
        return translated
    except Exception as e:
        print(f"LLM Translation error for '{text[:50]}...': {e}")
        return text

def llm_translate_batch(texts):
    """Translates a list of texts to English using GPT-5.1 sequentially."""
    if not texts:
        return []
        
    results = []
    total = len(texts)
    for i, text in enumerate(texts):
        if i % 10 == 0:
            print(f"    Translating {i+1}/{total}...")
        results.append(llm_translate(text))
        
    return results

def llm_classify(assignee):
    """
    Classifies a single assignee into [MARS, GENERAL MILLS, PEPSICO, CANDIDATE] using GPT-5.1.
    """
    if not assignee:
        return "CANDIDATE"
        
    prompt = f"""
    Classify the following company into one of these categories: 
    [MARS, GENERAL MILLS, PEPSICO, CANDIDATE].
    
    CRITICAL RULES:
    1. "Mars" refers ONLY to the global confectionery and pet care company (Mars, Incorporated) and its known subsidiaries (Wrigley, Royal Canin).
    2. Any other company with "Mars" in the name (e.g., "Mars Co., Ltd.", "Mars Fish", "Mars Settlement", "Mars Wintec") MUST be classified as CANDIDATE.
    3. If you are unsure, default to CANDIDATE.
    
    Instructions:
    1. Strip all legal suffixes (Inc, LLC, Ltd, GmbH, etc.), punctuation, and capitalization. 
       - Example: "Mars, Incorporated" -> "mars"
       - Example: "General Mills Operations, LLC" -> "general mills operations"
    
    2. **CLASSIFY**:
       - **CORE**: If the normalized name is a subsidiary or brand of one of the parents (Mars, General Mills, PepsiCo), return the Parent Company name (MARS, GENERAL MILLS, PEPSICO).
         - "mars" -> MARS
         - "general mills" -> GENERAL MILLS
         - "pepsico" -> PEPSICO
         - "wrigley" -> MARS (Subsidiary)
         - "mars incorporated" -> MARS

       
       - **CANDIDATE**: ALL other companies, regardless of industry, are CANDIDATE.
         - "mars new materials" -> CANDIDATE (Ambiguous/Different Industry)
         - "anhui precision tools" -> CANDIDATE
         - "university of california" -> CANDIDATE
         - "unknown entity" -> CANDIDATE
        - Some company's are tricky to classify, for example:
         - OW INVESTORS, LLC. (DBA MARS COMPANY) -> CANDIDATE
         - MARS COMPANY -> CANDIDATE
         - Liuzhou Mars Fish Intelligent Technology Co., Ltd. -> CANDIDATE
         - Wuning County Mars Settlement Technology Co., Ltd. -> CANDIDATE
         - Mars Wintec Co., Ltd. -> CANDIDATE
         - Mars Co., Ltd. -> CANDIDATE
         - Mars Information Technology -> CANDIDATE
         
    
    3. Return ONLY the classification string.
    
    Company: {assignee}
    """
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a corporate structure expert. Return ONLY the classification."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
        )
        classification = response.choices[0].message.content.strip().upper()
        
        # Validate output
        valid_parents = ["MARS", "GENERAL MILLS", "PEPSICO", "CANDIDATE"]
        
        # Direct match
        if classification in valid_parents:
            return classification
            
        # Fuzzy match
        for vp in valid_parents:
            if vp in classification:
                return vp
                
        return "CANDIDATE" # Default to CANDIDATE if unclear
        
    except Exception as e:
        print(f"Classification error for '{assignee}': {e}")
        return "CANDIDATE" # Default to CANDIDATE on error

def llm_summarize_cluster(cluster_id, titles):
    """Generates a label and summary for a cluster using GPT-5.1."""
    prompt = f"""
    Analyze the following list of patent titles from a cluster:
    
    {titles} #change this parameter if title + abstract + etc. are to be used for embeddings
    
    1. Provide a short, descriptive Label (max 5 words) for this cluster.
    2. Provide a 1-sentence Summary of the common theme.
    
    Format:
    Label: [Label]
    Summary: [Summary]
    """
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a patent analysis expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
        )
        content = response.choices[0].message.content.strip()
        
        # Parse output
        label = "Unknown"
        summary = "No summary available"
        
        for line in content.split('\n'):
            if line.startswith("Label:"):
                label = line.replace("Label:", "").strip()
            elif line.startswith("Summary:"):
                summary = line.replace("Summary:", "").strip()
                
        return label, summary
    except Exception as e:
        print(f"LLM Summarization error for Cluster {cluster_id}: {e}")
        return "Unknown", "Error in summarization"

def llm_strategic_analysis(cluster_summaries, emerging_competitors):
    """Generates strategic insights for Nestle based on clusters and emerging competitors."""
    
    clusters_text = "\n".join([f"Cluster {c['Cluster ID']}: {c['Label']} - {c['Summary']} (Size: {c['Total Size']})" for c in cluster_summaries if c['Cluster ID'] != -1])
    emerging_text = ", ".join(emerging_competitors[:50]) # Limit to top 50 to fit context
    
    prompt = f"""
    You are a Strategic Advisor to Nestle. Analyze the following patent clusters and list of emerging competitors.
    
    Competitor Patent Clusters (Mars, General Mills, PepsiCo):
    {clusters_text}
    
    Identified Emerging Competitors:
    {emerging_text}
    
    Provide a strategic report with the following sections:
    1. White Space Opportunities: Areas where Nestle could innovate or expand that are currently under-explored by these competitors.
    2. Threat Analysis: Key technologies or product lines where competitors are heavily investing.
    3. Emerging Competitor Insights: Specific threats or partnership opportunities from the emerging competitors list.
    
    Format the output as a clean, professional report.
    """
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a strategic business consultant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Strategic Analysis error: {e}")
        return "Error generating strategic analysis."

def generate_embeddings(text_list, model="text-embedding-3-small", batch_size=20):
    """Generates embeddings for a list of texts using Azure OpenAI with retry logic."""
    embeddings = []
    total = len(text_list)
    
    for i in range(0, total, batch_size):
        batch = text_list[i:i+batch_size]
        # Replace newlines to avoid issues
        batch = [text.replace("\n", " ") for text in batch]
        
        retries = 0
        max_retries = 5
        while retries < max_retries:
            try:
                response = client.embeddings.create(input=batch, model=model)
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)
                break # Success, exit retry loop
            except Exception as e:
                if "429" in str(e) or "RateLimitReached" in str(e):
                    wait_time = (2 ** retries) * 5 # Exponential backoff: 5, 10, 20, 40, 80
                    print(f"  Rate limit hit. Retrying batch {i//batch_size + 1} in {wait_time} seconds...")
                    time.sleep(wait_time)
                    retries += 1
                else:
                    print(f"Error generating embeddings: {e}")
                    raise e
        
        if retries == max_retries:
             print(f"Failed to generate embeddings for batch {i//batch_size + 1} after {max_retries} retries.")
             raise Exception("Max retries exceeded for embeddings.")

        if i % 100 == 0:
            print(f"  Generated {i}/{total} embeddings...")
            
    return embeddings

def filter_assignees(df):
    """Filters assignees based on LLM classification."""
    
    print("\n--- Assignee Filtering (LLM Classification) ---")
    
    # Optimize: Translate unique assignees only
    unique_assignees = df['assignee'].dropna().unique().tolist()
    print(f"Translating {len(unique_assignees)} unique assignees...")
    
    # Batch translate unique assignees
    translated_assignees = []
    for i in range(0, len(unique_assignees), 50):
        batch = unique_assignees[i:i+50]
        translated_assignees.extend(llm_translate_batch(batch))
        
    # Create map
    translation_map = dict(zip(unique_assignees, translated_assignees))
    df['assignee_translated'] = df['assignee'].map(translation_map)
    
    # Classify unique translated assignees
    print(f"Classifying {len(translated_assignees)} unique assignees (sequentially)...")
    classifications = []
    
    # Sequential classification
    for i, assignee in enumerate(translated_assignees):
        Print progress for feedback
        if i % 10 == 0:
            print(f"  Classifying {i+1}/{len(translated_assignees)}...")
        classifications.append(llm_classify(assignee))
        
    # Create classification map (Translated Name -> Parent)
    classification_map = dict(zip(translated_assignees, classifications))
    
    # Apply to DataFrame
    df['Most Likely Parent Company'] = df['assignee_translated'].map(classification_map)
    
    return df.copy()

def clean_text_for_excel(text):
    """Removes illegal characters for Excel."""
    if not isinstance(text, str):
        return text
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', text)

class PatentAnalyzer:
    def __init__(self, data_dir=None):
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "..", "data")
        self.csv_path = os.path.join(self.data_dir, "AllPatents.csv")
        self.cached_excel_path = os.path.join(self.data_dir, "AllPatents_Translated.xlsx")
        self.df_filtered = None
        self.df_dedup = None
        self.embeddings = None
        self.clusterer = None
        self.umap_reducer = None
        self.X_core_umap = None
        self.X_candidate_umap = None
        self.core_labels = None
        self.candidate_labels = None
        self.cluster_summaries = []
        self.dbcv_score = 0.0

    def load_and_process_data(self):
        if os.path.exists(self.cached_excel_path):
            print(f"Found cached translated data at: {self.cached_excel_path}")
            print("Loading cached data...")
            self.df_filtered = pd.read_excel(self.cached_excel_path)
            print(f"Loaded {len(self.df_filtered)} rows from cache.")
            
            # Ensure combined_text exists (it should from preprocess script)
            if 'combined_text' not in self.df_filtered.columns:
                 # Fallback if cache is old/broken
                 print("Warning: 'combined_text' not found in cache. Re-creating...")
                 self.df_filtered['combined_text'] = (
                    self.df_filtered['title_translated'].astype(str) + " " + 
                    self.df_filtered['abstract_translated'].astype(str) + " " + 
                    self.df_filtered['claims_processed'].astype(str)
                )
            
            # Force Re-classification to apply new prompt rules (e.g. for Mars)
            print("Re-running assignee classification to apply updated rules...")
            self.df_filtered = filter_assignees(self.df_filtered)
            print("Re-classification complete.")
                
        else:
            print(f"Cached data not found. Reading original data from: {self.csv_path}")
            df = pd.read_csv(self.csv_path)
            # df = df.head(20) # Uncomment for testing with small subset
            print(f"Initial rows: {len(df)}")
            
            # 1. Translation and Assignee Filtering
            self.df_filtered = filter_assignees(df)
            print(f"Rows after assignee filtering: {len(self.df_filtered)}")
            
            # 2. Translate Content
            print("Translating titles and abstracts (sequentially)...")
            
            def process_sequentially(data_list):
                return llm_translate_batch(data_list)

            print("  Translating Titles...")
            self.df_filtered['title_translated'] = process_sequentially(self.df_filtered['title'].tolist())
            
            print("  Translating Abstracts...")
            self.df_filtered['abstract_translated'] = process_sequentially(self.df_filtered['abstract'].tolist())
            
            # 3. Process Claims (Strip Tags + Translate)
            print("  Processing Claims (Stripping Tags & Translating)...")
            claims = self.df_filtered['claims'].tolist()
            
            print("    Stripping tags...")
            claims_stripped = [strip_tags(c) for c in claims]
            
            print("    Translating stripped claims...")
            self.df_filtered['claims_processed'] = process_sequentially(claims_stripped)
            
            # Combine text for embedding
            # We use the TRANSLATED title/abstract and PROCESSED claims
            self.df_filtered['combined_text'] = (
                self.df_filtered['title_translated'].astype(str) + " " + 
                self.df_filtered['abstract_translated'].astype(str) + " " + 
                self.df_filtered['claims_processed'].astype(str)
            ).str.lower().str.strip()
        
        # Ensure combined_text is normalized (lower case, stripped, internal whitespace collapsed)
        self.df_filtered['combined_text'] = self.df_filtered['combined_text'].astype(str).str.lower().apply(lambda x: " ".join(x.split()))

        # Sort by legal_status to prioritize 'Active'
        self.df_filtered['is_active'] = self.df_filtered['legal_status'].astype(str).str.contains('Active', case=False, na=False)
        self.df_filtered = self.df_filtered.sort_values(by=['is_active', 'publication_number'], ascending=[False, True])
        
        return self.df_filtered

    def deduplicate(self):
        # Deduplication with Fuzzy Matching (TF-IDF + Cosine Similarity)
        print("Running Fuzzy Deduplication...")
        
        # 1. Vectorize
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(self.df_filtered['combined_text'])
        
        # 2. Compute Cosine Similarity
        cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
        
        # 3. Build Graph of Connected Components
        FUZZY_THRESHOLD = 0.90
        
        G = nx.Graph()
        G.add_nodes_from(self.df_filtered.index)
        
        rows, cols = np.where(np.triu(cosine_sim, k=1) >= FUZZY_THRESHOLD)
        
        for r, c in zip(rows, cols):
            idx1 = self.df_filtered.index[r]
            idx2 = self.df_filtered.index[c]
            G.add_edge(idx1, idx2)
            
        components = list(nx.connected_components(G))
        
        print(f"Found {len(components)} groups of patents (unique entities).")
        
        keep_indices = []
        self.index_to_kept = {idx: idx for idx in self.df_filtered.index}
        rep_duplicate_counts = {}
        
        for component in components:
            comp_list = list(component)
            comp_df = self.df_filtered.loc[comp_list]
            comp_df = comp_df.sort_values(by=['is_active', 'publication_number'], ascending=[False, True])
            
            best_rep_idx = comp_df.index[0]
            keep_indices.append(best_rep_idx)
            
            rep_duplicate_counts[best_rep_idx] = len(comp_list)
            
            for idx in comp_list:
                self.index_to_kept[idx] = best_rep_idx
                
        self.df_dedup = self.df_filtered.loc[keep_indices].copy()
        self.df_dedup['duplicate_count'] = self.df_dedup.index.map(rep_duplicate_counts)
        
        print(f"Rows after deduplication: {len(self.df_dedup)}")
        print(f"Total patents represented (including duplicates): {self.df_dedup['duplicate_count'].sum()}")
        return self.df_dedup

    def compute_embeddings(self):
        texts_to_embed = self.df_dedup['combined_text'].tolist()
        print(f"Generating embeddings for {len(texts_to_embed)} patents (no cache)...")
        self.embeddings = generate_embeddings(texts_to_embed, model="text-embedding-3-small")
        return self.embeddings

    def run_clustering(self, min_cluster_size=10, min_samples=5, umap_neighbors=30, umap_components=None):
        X = np.array(self.embeddings)
        if len(X) == 0:
            return
            
        X_normalized = normalize(X)
        
        print("\n--- Clustering Analysis (HDBSCAN Two-Stage) ---")
        
        core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = self.df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        X_core = X_normalized[core_mask]
        X_candidate = X_normalized[candidate_mask]
        
        print(f"Core Patents: {len(X_core)}")
        print(f"Candidate Patents: {len(X_candidate)}")
        
        if len(X_core) < 5:
            print("Not enough core patents for clustering. Aborting.")
            return

        print("Reducing dimensionality with UMAP...")
        n_samples = len(X_core)
        if umap_components is None:
            umap_components = min(500, n_samples - 2)
        print(f"  UMAP n_components set to: {umap_components}")
        
        self.umap_reducer = umap.UMAP(n_neighbors=umap_neighbors, n_components=umap_components, metric='cosine', random_state=42, n_jobs=1)
        self.X_core_umap = self.umap_reducer.fit_transform(X_core)
        
        if len(X_candidate) > 0:
            self.X_candidate_umap = self.umap_reducer.transform(X_candidate)
        else:
            self.X_candidate_umap = np.array([])
            
        print(f"Running HDBSCAN on CORE patents with min_cluster_size={min_cluster_size}, min_samples={min_samples}, method='eom'...")
        
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, 
            min_samples=min_samples,
            cluster_selection_method='eom',
            metric='euclidean', 
            prediction_data=True,
            gen_min_span_tree=True
        )
        self.clusterer.fit(self.X_core_umap)
        
        # Analytics
        self.dbcv_score = self.clusterer.relative_validity_
        print(f"DBCV Score (Relative Validity): {self.dbcv_score:.4f}")
        
        self.core_labels = self.clusterer.labels_
        
        # Noise Rescue
        noise_indices = np.where(self.core_labels == -1)[0]
        if len(noise_indices) > 0:
            print(f"Attempting to rescue {len(noise_indices)} noise points using Soft Clustering...")
            soft_clusters = hdbscan.all_points_membership_vectors(self.clusterer)
            rescued_count = 0
            for idx in noise_indices:
                probs = soft_clusters[idx]
                best_cluster = np.argmax(probs)
                best_prob = probs[best_cluster]
                if best_prob > 0.0:
                    self.core_labels[idx] = best_cluster
                    rescued_count += 1
            print(f"  Rescued {rescued_count}/{len(noise_indices)} noise points.")
        
        # Predict on CANDIDATES
        self.candidate_labels = np.full(len(X_candidate), -1)
        if len(X_candidate) > 0 and len(np.unique(self.core_labels)) > 1:
            print("Predicting clusters for CANDIDATE patents using KNN (k=5)...")
            train_mask = self.core_labels != -1
            X_train = X_core[train_mask]
            y_train = self.core_labels[train_mask]
            
            if len(X_train) > 0:
                knn = KNeighborsClassifier(n_neighbors=min_cluster_size, metric='cosine')
                knn.fit(X_train, y_train)
                probs = knn.predict_proba(X_candidate)
                max_probs = np.max(probs, axis=1)
                predictions = knn.predict(X_candidate)
                
                KNN_THRESHOLD = 0.8
                print(f"  Applying probability threshold: {KNN_THRESHOLD}")
                
                assigned_count = 0
                for i in range(len(X_candidate)):
                    if max_probs[i] >= KNN_THRESHOLD:
                        self.candidate_labels[i] = predictions[i]
                        assigned_count += 1
                print(f"  Assigned {assigned_count}/{len(X_candidate)} candidates to clusters based on KNN.")
            else:
                print("  No valid core clusters (all noise) to train KNN.")
        
        # Assign labels back to DataFrame
        final_labels = np.full(len(self.df_dedup), -1)
        final_labels[core_mask] = self.core_labels
        final_labels[candidate_mask] = self.candidate_labels
        self.df_dedup['Cluster ID'] = final_labels
        
        # Map back to all patents
        kept_to_cluster = self.df_dedup['Cluster ID'].to_dict()
        self.df_filtered['Cluster ID'] = self.df_filtered.index.map(self.index_to_kept).map(kept_to_cluster)
        self.df_filtered['Cluster ID'] = self.df_filtered['Cluster ID'].fillna(-1).astype(int)
        
        return self.clusterer

    def run_spectral_clustering(self, n_clusters=12):
        """Runs Spectral Clustering on the embeddings."""
        X = np.array(self.embeddings)
        if len(X) == 0:
            return

        X_normalized = normalize(X)
        
        print(f"\n--- Spectral Clustering (n_clusters={n_clusters}) ---")
        
        core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = self.df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        X_core = X_normalized[core_mask]
        X_candidate = X_normalized[candidate_mask]
        
        if len(X_core) < n_clusters:
            print("Not enough core patents for Spectral Clustering. Aborting.")
            return

        # Spectral Clustering
        self.clusterer = SpectralClustering(n_clusters=n_clusters, affinity='nearest_neighbors', random_state=42, n_jobs=-1)
        self.core_labels = self.clusterer.fit_predict(X_core)
        
        # Calculate Silhouette Score as a proxy for quality (DBCV isn't native to Spectral)
        try:
            self.dbcv_score = silhouette_score(X_core, self.core_labels)
            print(f"Silhouette Score: {self.dbcv_score:.4f}")
        except:
            self.dbcv_score = 0.0
            
        # Predict on CANDIDATES
        # Spectral Clustering doesn't have a predict method for new points out of the box.
        # We can use KNN to assign candidates to the nearest spectral cluster.
        self.candidate_labels = np.full(len(X_candidate), -1)
        if len(X_candidate) > 0:
            print("Predicting clusters for CANDIDATE patents using KNN (k=5)...")
            knn = KNeighborsClassifier(n_neighbors=5, metric='cosine')
            knn.fit(X_core, self.core_labels)
            self.candidate_labels = knn.predict(X_candidate)
            
        # Assign labels back to DataFrame
        final_labels = np.full(len(self.df_dedup), -1)
        final_labels[core_mask] = self.core_labels
        final_labels[candidate_mask] = self.candidate_labels
        self.df_dedup['Cluster ID'] = final_labels
        
        # Map back to all patents
        kept_to_cluster = self.df_dedup['Cluster ID'].to_dict()
        self.df_filtered['Cluster ID'] = self.df_filtered.index.map(self.index_to_kept).map(kept_to_cluster)
        self.df_filtered['Cluster ID'] = self.df_filtered['Cluster ID'].fillna(-1).astype(int)
        
        # For visualization, we still need 2D coordinates. 
        print("Generating Spectral Embeddings for visualization...")
        embedding = SpectralEmbedding(n_components=2, affinity='nearest_neighbors', random_state=42)
        self.X_core_umap = embedding.fit_transform(X_core)
        if self.X_core_umap is None: # Wait, I just overwrote it.
             pass 
        self.X_candidate_umap = np.zeros((len(X_candidate), 2)) # Placeholder as transform is hard
        
        return self.clusterer

    def run_kmeans(self, n_clusters=8):
        """Runs K-Means clustering on the embeddings."""
        X = np.array(self.embeddings)
        if len(X) == 0:
            return

        X_normalized = normalize(X)
        
        print(f"\n--- K-Means Clustering (n_clusters={n_clusters}) ---")
        
        core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = self.df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        X_core = X_normalized[core_mask]
        X_candidate = X_normalized[candidate_mask]
        
        if len(X_core) < n_clusters:
            print("Not enough core patents for K-Means. Aborting.")
            return

        # K-Means
        self.clusterer = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.core_labels = self.clusterer.fit_predict(X_core)
        
        # Calculate Silhouette Score
        try:
            self.dbcv_score = silhouette_score(X_core, self.core_labels)
            print(f"Silhouette Score: {self.dbcv_score:.4f}")
        except:
            self.dbcv_score = 0.0
            
        # Predict on CANDIDATES
        self.candidate_labels = np.full(len(X_candidate), -1)
        if len(X_candidate) > 0:
            print("Predicting clusters for CANDIDATE patents using K-Means model...")
            self.candidate_labels = self.clusterer.predict(X_candidate)
            
        # Assign labels back to DataFrame
        final_labels = np.full(len(self.df_dedup), -1)
        final_labels[core_mask] = self.core_labels
        final_labels[candidate_mask] = self.candidate_labels
        self.df_dedup['Cluster ID'] = final_labels
        
        # Map back to all patents
        kept_to_cluster = self.df_dedup['Cluster ID'].to_dict()
        self.df_filtered['Cluster ID'] = self.df_filtered.index.map(self.index_to_kept).map(kept_to_cluster)
        self.df_filtered['Cluster ID'] = self.df_filtered['Cluster ID'].fillna(-1).astype(int)
        
        # Visualization: Use UMAP
        if self.X_core_umap is None:
            print("Generating UMAP embeddings for visualization...")
            n_samples = len(X_core)
            umap_components = min(500, n_samples - 2)
            self.umap_reducer = umap.UMAP(n_neighbors=30, n_components=2, metric='cosine', random_state=42, n_jobs=1)
            self.X_core_umap = self.umap_reducer.fit_transform(X_core)
            if len(X_candidate) > 0:
                self.X_candidate_umap = self.umap_reducer.transform(X_candidate)
            else:
                self.X_candidate_umap = np.array([])
        
        return self.clusterer

    def run_laplacian_hdbscan(self, min_cluster_size=10, min_samples=5):
        """Runs Laplacian Eigenmaps followed by HDBSCAN."""
        X = np.array(self.embeddings)
        if len(X) == 0:
            return

        X_normalized = normalize(X)
        
        print("\n--- Laplacian Eigenmaps + HDBSCAN ---")
        
        core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = self.df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        X_core = X_normalized[core_mask]
        X_candidate = X_normalized[candidate_mask]
        
        if len(X_core) < 5:
            print("Not enough core patents. Aborting.")
            return

        # Laplacian Eigenmaps (Spectral Embedding)
        n_components = 15
        print(f"Reducing dimensionality with Laplacian Eigenmaps (n_components={n_components})...")
        embedding = SpectralEmbedding(n_components=n_components, affinity='nearest_neighbors', random_state=42)
        X_core_laplacian = embedding.fit_transform(X_core)
        
        # HDBSCAN
        print(f"Running HDBSCAN on Laplacian embeddings...")
        self.clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, 
            min_samples=min_samples,
            cluster_selection_method='eom',
            metric='euclidean', 
            prediction_data=True,
            gen_min_span_tree=True
        )
        self.clusterer.fit(X_core_laplacian)
        
        self.dbcv_score = self.clusterer.relative_validity_
        print(f"DBCV Score: {self.dbcv_score:.4f}")
        
        self.core_labels = self.clusterer.labels_
        
        # Noise Rescue (same as before)
        noise_indices = np.where(self.core_labels == -1)[0]
        if len(noise_indices) > 0:
            soft_clusters = hdbscan.all_points_membership_vectors(self.clusterer)
            for idx in noise_indices:
                probs = soft_clusters[idx]
                best_cluster = np.argmax(probs)
                if probs[best_cluster] > 0.0:
                    self.core_labels[idx] = best_cluster
        
        self.candidate_labels = np.full(len(X_candidate), -1)
        if len(X_candidate) > 0:
            print("Predicting clusters for CANDIDATE patents using KNN on original embeddings...")
            knn = KNeighborsClassifier(n_neighbors=5, metric='cosine')
            train_mask = self.core_labels != -1
            if np.sum(train_mask) > 0:
                knn.fit(X_core[train_mask], self.core_labels[train_mask])
                self.candidate_labels = knn.predict(X_candidate)
        
        # Assign labels
        final_labels = np.full(len(self.df_dedup), -1)
        final_labels[core_mask] = self.core_labels
        final_labels[candidate_mask] = self.candidate_labels
        self.df_dedup['Cluster ID'] = final_labels
        
        # Map back
        kept_to_cluster = self.df_dedup['Cluster ID'].to_dict()
        self.df_filtered['Cluster ID'] = self.df_filtered.index.map(self.index_to_kept).map(kept_to_cluster)
        self.df_filtered['Cluster ID'] = self.df_filtered['Cluster ID'].fillna(-1).astype(int)
        
        # Visualization: Use the first 2 components of Laplacian
        self.X_core_umap = X_core_laplacian[:, :2]
        self.X_candidate_umap = np.zeros((len(X_candidate), 2))
        
        return self.clusterer

    def compare_clustering_methods(self):
        """Runs UMAP+HDBSCAN, Spectral, and Laplacian+HDBSCAN and compares metrics."""
        results = []
        
        # 1. UMAP + HDBSCAN
        print("Running UMAP + HDBSCAN for comparison...")
        self.run_clustering() # Default params
        score_umap = self.dbcv_score
        # Calculate Silhouette too for fair comparison (DBCV is HDBSCAN specific)
        X_core = normalize(np.array(self.embeddings))[self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])]
        sil_umap = silhouette_score(X_core, self.core_labels) if len(set(self.core_labels)) > 1 else -1
        results.append({"Method": "UMAP + HDBSCAN", "DBCV": score_umap, "Silhouette": sil_umap})
        
        # 2. Spectral Clustering
        print("Running Spectral Clustering for comparison...")
        self.run_spectral_clustering()
        sil_spectral = self.dbcv_score # We stored silhouette in dbcv_score for spectral
        results.append({"Method": "Spectral Clustering", "DBCV": "N/A", "Silhouette": sil_spectral})
        
        # 3. Laplacian + HDBSCAN
        print("Running Laplacian + HDBSCAN for comparison...")
        self.run_laplacian_hdbscan()
        score_lap = self.dbcv_score
        sil_lap = silhouette_score(X_core, self.core_labels) if len(set(self.core_labels)) > 1 else -1
        results.append({"Method": "Laplacian + HDBSCAN", "DBCV": score_lap, "Silhouette": sil_lap})
        
        # 4. K-Means
        print("Running K-Means for comparison...")
        self.run_kmeans()
        sil_kmeans = self.dbcv_score
        results.append({"Method": "K-Means", "DBCV": "N/A", "Silhouette": sil_kmeans})
        
        return pd.DataFrame(results)

    def optimize_hyperparameters(self, algorithm="UMAP + HDBSCAN"):
        """
        Optimizes hyperparameters for the selected algorithm to maximize DBCV or Silhouette score.
        Returns the best parameters and the best score.
        """
        best_params = {}
        best_score = -1.0
        
        print(f"\n--- Optimizing Hyperparameters for {algorithm} ---")
        
        if algorithm == "UMAP + HDBSCAN" or algorithm == "Laplacian + HDBSCAN":
            # Grid search for HDBSCAN parameters
            min_cluster_sizes = [5, 10, 15, 20, 30]
            min_samples_list = [1, 5, 10, 15]
            
            
            # Ensure we have embeddings and dimensionality reduction done
            if algorithm == "UMAP + HDBSCAN":
                if self.X_core_umap is None:
                    self.run_clustering(min_cluster_size=10, min_samples=5) # Run once to get UMAP
            else:
                if self.X_core_umap is None: # Laplacian stores in same var
                    self.run_laplacian_hdbscan(min_cluster_size=10, min_samples=5)
            
            X_core_for_opt = self.X_core_umap
            
            if len(X_core_for_opt) == 0:
                return {}, -1.0

            for mcs in min_cluster_sizes:
                for ms in min_samples_list:
                    try:
                        clusterer = hdbscan.HDBSCAN(
                            min_cluster_size=mcs, 
                            min_samples=ms,
                            cluster_selection_method='eom',
                            metric='euclidean', 
                            gen_min_span_tree=True
                        )
                        clusterer.fit(X_core_for_opt)
                        score = clusterer.relative_validity_
                        
                        print(f"  Params: min_cluster_size={mcs}, min_samples={ms} -> DBCV: {score:.4f}")
                        
                        if score > best_score:
                            best_score = score
                            best_params = {'min_cluster_size': mcs, 'min_samples': ms}
                    except Exception as e:
                        print(f"  Error with params {mcs}, {ms}: {e}")
                        
        elif algorithm == "Spectral Clustering":
            # Grid search for n_clusters
            n_clusters_list = [5, 8, 10, 12, 15, 20, 25, 30]
            
            # Need normalized embeddings
            X = np.array(self.embeddings)
            X_normalized = normalize(X)
            core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
            X_core = X_normalized[core_mask]
            
            if len(X_core) < max(n_clusters_list):
                 return {}, -1.0

            for nc in n_clusters_list:
                try:
                    clusterer = SpectralClustering(n_clusters=nc, affinity='nearest_neighbors', random_state=42, n_jobs=-1)
                    labels = clusterer.fit_predict(X_core)
                    
                    # Use Silhouette Score
                    if len(set(labels)) > 1:
                        score = silhouette_score(X_core, labels)
                    else:
                        score = -1.0
                        
                    print(f"  Params: n_clusters={nc} -> Silhouette: {score:.4f}")
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'n_clusters': nc}
                except Exception as e:
                    print(f"  Error with params {nc}: {e}")
                    
        elif algorithm == "K-Means":
            # Grid search for n_clusters
            n_clusters_list = [5, 8, 10, 12, 15, 20, 25, 30]
            
            X = np.array(self.embeddings)
            X_normalized = normalize(X)
            core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
            X_core = X_normalized[core_mask]
            
            if len(X_core) < max(n_clusters_list):
                 return {}, -1.0

            for nc in n_clusters_list:
                try:
                    clusterer = KMeans(n_clusters=nc, random_state=42, n_init=10)
                    labels = clusterer.fit_predict(X_core)
                    
                    if len(set(labels)) > 1:
                        score = silhouette_score(X_core, labels)
                    else:
                        score = -1.0
                        
                    print(f"  Params: n_clusters={nc} -> Silhouette: {score:.4f}")
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'n_clusters': nc}
                except Exception as e:
                    print(f"  Error with params {nc}: {e}")
                    
        elif algorithm == "K-Means":
            # Grid search for n_clusters
            n_clusters_list = [5, 8, 10, 12, 15, 20, 25, 30]
            
            X = np.array(self.embeddings)
            X_normalized = normalize(X)
            core_mask = self.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
            X_core = X_normalized[core_mask]
            
            if len(X_core) < max(n_clusters_list):
                 return {}, -1.0

            for nc in n_clusters_list:
                try:
                    clusterer = KMeans(n_clusters=nc, random_state=42, n_init=10)
                    labels = clusterer.fit_predict(X_core)
                    
                    if len(set(labels)) > 1:
                        score = silhouette_score(X_core, labels)
                    else:
                        score = -1.0
                        
                    print(f"  Params: n_clusters={nc} -> Silhouette: {score:.4f}")
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'n_clusters': nc}
                except Exception as e:
                    print(f"  Error with params {nc}: {e}")
                    
        print(f"Best Params: {best_params} with Score: {best_score:.4f}")
        return best_params, best_score

    def generate_summaries(self):
        print("\n--- Generating Cluster Summaries ---")
        self.cluster_summaries = []
        
        cluster_counts_total = self.df_filtered['Cluster ID'].value_counts()
        cluster_counts_unique = self.df_dedup['Cluster ID'].value_counts()
        unique_labels = sorted(self.df_filtered['Cluster ID'].unique())
        
        for cluster_id in unique_labels:
            total_size = cluster_counts_total.get(cluster_id, 0)
            unique_size = cluster_counts_unique.get(cluster_id, 0)
            dedup_count = total_size - unique_size
            
            if cluster_id == -1:
                label = "Noise / Outliers"
                summary = "Documents that did not fit well into any specific cluster."
                print(f"Cluster {cluster_id}: {label} (Total: {total_size}, Unique: {unique_size})")
            else:
                cluster_titles = self.df_dedup[self.df_dedup['Cluster ID'] == cluster_id]['title_translated'].tolist()
                sample_titles = cluster_titles[:10] 
                label, summary = llm_summarize_cluster(cluster_id, "\n".join(sample_titles))
                print(f"Cluster {cluster_id}: {label} (Total: {total_size}, Unique: {unique_size})")
            
            self.cluster_summaries.append({
                "Cluster ID": cluster_id,
                "Label": label,
                "Summary": summary,
                "Total Size": total_size,
                "Unique Size": unique_size,
                "Deduplicated Count": dedup_count,
                "Duplicates Removed": dedup_count
            })
        return self.cluster_summaries

    def save_results(self):
        output_path = os.path.join(self.data_dir, "patentClusters.xlsx")
        
        if 'claims' not in self.df_filtered.columns: self.df_filtered['claims'] = ""
        
        output_columns = [
            'publication_number', 'title', 'title_translated', 'abstract', 'abstract_translated', 
            'claims', 'claims_processed', 'assignee', 'assignee_translated', 
            'Most Likely Parent Company', 'legal_status', 'Cluster ID'
        ]
        
        df_dedup_save = self.df_dedup.rename(columns={'claims_processed': 'claims_stripped_translated'})
        df_filtered_save = self.df_filtered.rename(columns={'claims_processed': 'claims_stripped_translated'})
        
        output_columns = [c if c != 'claims_processed' else 'claims_stripped_translated' for c in output_columns]
        cols_to_save = [c for c in output_columns if c in df_dedup_save.columns]
        
        print(f"Saving results to {output_path}...")
        
        for col in cols_to_save:
            if df_dedup_save[col].dtype == object:
                df_dedup_save[col] = df_dedup_save[col].apply(clean_text_for_excel)
            if df_filtered_save[col].dtype == object:
                df_filtered_save[col] = df_filtered_save[col].apply(clean_text_for_excel)
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df_dedup_save[cols_to_save].to_excel(writer, sheet_name='Patents', index=False)
            df_filtered_save[cols_to_save].to_excel(writer, sheet_name='All Patents', index=False)
            pd.DataFrame(self.cluster_summaries).to_excel(writer, sheet_name='Cluster Summaries', index=False)
            
        print("Done.")

def main():
    analyzer = PatentAnalyzer()
    analyzer.load_and_process_data()
    analyzer.deduplicate()
    analyzer.compute_embeddings()
    analyzer.run_clustering()
    
    # Let's add a simple plot method or just do it here for the script run
    if analyzer.clusterer:
        plots_dir = os.path.join(os.path.dirname(__file__), "..", "plots")
        os.makedirs(plots_dir, exist_ok=True)
        print(f"Saving plots to: {plots_dir}")
        
        plt.figure(figsize=(10, 6))
        analyzer.clusterer.condensed_tree_.plot(select_clusters=True, selection_palette=sns.color_palette())
        plt.title('HDBSCAN Condensed Tree')
        plt.savefig(os.path.join(plots_dir, 'condensed_tree.png'))
        plt.close()
        
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(analyzer.X_core_umap[:, 0], analyzer.X_core_umap[:, 1], c=analyzer.core_labels, cmap='Spectral', s=10, alpha=0.6)
        plt.colorbar(scatter, label='Cluster ID')
        plt.title(f'HDBSCAN Clusters in UMAP Space (DBCV: {analyzer.dbcv_score:.2f})')
        plt.savefig(os.path.join(plots_dir, 'clusters_umap.png'))
        plt.close()

    analyzer.generate_summaries()
    analyzer.save_results()

if __name__ == "__main__":
    main()