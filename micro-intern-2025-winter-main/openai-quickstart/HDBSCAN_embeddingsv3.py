"""
Example: Generate embeddings for patent text using Azure OpenAI with advanced filtering, clustering, and LLM summarization.
"""

import os
import re
import time
import warnings
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import AzureOpenAI
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
import hdbscan
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import umap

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

def strip_tags(text):
    """
    Removes all HTML/XML tags (e.g., <div>, <seg>) from text using regex.
    """
    if not isinstance(text, str):
        return ""
    return re.sub(r'<[^>]+>', ' ', text).strip()

def is_english(text):
    """Checks if text is likely English (ASCII + common punctuation)."""
    if not isinstance(text, str) or not text.strip():
        return True # Treat empty/non-string as "English" (no translation needed)
    try:
        # Allow a small fraction of non-ASCII (e.g. smart quotes, copyright symbol)
        # But mostly ASCII.
        # Simple heuristic: if > 95% characters are ASCII, assume English/Safe.
        ascii_chars = sum(1 for c in text if ord(c) < 128)
        ratio = ascii_chars / len(text)
        return ratio > 0.95
    except:
        return False

def llm_translate(text):
    """Translates text to English using GPT-5.1."""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Optimization: Skip if already English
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
    Classifies a single assignee into [MARS, GENERAL MILLS, PEPSICO, CANDIDATE, None] using GPT-5.1.
    """
    if not assignee:
        return "None"
        
    prompt = f"""
    Classify the following company into one of these categories: 
    [MARS, GENERAL MILLS, PEPSICO, CANDIDATE, NONE].
    
    Rules:
    1. **CORE**: If the company is a subsidiary or brand of one of the parents (Mars, General Mills, PepsiCo), return the Parent Company name.
       - "Mars" (Confectionery/Petcare) -> MARS.
    2. **CANDIDATE**: If the company is a competitor, industry peer, or AMBIGUOUS entity, return 'CANDIDATE'.
       - "Mars New Materials" -> CANDIDATE (Different industry/ambiguous).
       - "Anhui Precision Tools" -> CANDIDATE (Likely unrelated but ambiguous).
       - "Mars Wintec" -> CANDIDATE. (ambiguous)
       - "Suzhou Golden Cat" -> CANDIDATE. (ambiguous)
    3. **NONE**: If the company is completely UNRELATED (e.g., university, machinery not specific to food, technology), return 'None'.
    4. Return ONLY the classification string.
    
    Company: {assignee}
    """
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a corporate structure and competitive intelligence expert. Return ONLY the classification."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
        )
        classification = response.choices[0].message.content.strip().upper()
        
        # Validate output
        valid_parents = ["MARS", "GENERAL MILLS", "PEPSICO", "CANDIDATE", "NONE"]
        
        # Direct match
        if classification in valid_parents:
            return classification
            
        # Fuzzy match
        for vp in valid_parents:
            if vp in classification:
                return vp
                
        return "None"
        
    except Exception as e:
        print(f"Classification error for '{assignee}': {e}")
        return "None"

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
def llm_strategic_analysis(cluster_summaries, emerging_competitors):
    """Generates strategic insights for Nestle based on clusters and emerging competitors."""
    
    clusters_text = "\n".join([f"Cluster {c['Cluster ID']}: {c['Label']} - {c['Summary']} (Size: {c['Size']})" for c in cluster_summaries if c['Cluster ID'] != -1])
    emerging_text = ", ".join(emerging_competitors[:50]) # Limit to top 50 to fit context
    
    prompt = f"""
    You are a Strategic Advisor to Nestle. Analyze the following patent clusters and list of emerging competitors.
    
    Competitor Patent Clusters (Mars, General Mills, PepsiCo):
    {clusters_text}
    
    Identified Emerging Competitors:
    {emerging_text}
    
    Provide a strategic report with the following sections:
    1. **White Space Opportunities**: Areas where Nestle could innovate or expand that are currently under-explored by these competitors.
    2. **Threat Analysis**: Key technologies or product lines where competitors are heavily investing.
    3. **Emerging Competitor Insights**: Specific threats or partnership opportunities from the emerging competitors list.
    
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
    # We can reuse llm_translate_batch but we need to chunk it if it's too large
    # 76 is small enough for one batch usually, but let's be safe with 50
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
        # Optional: Print progress for feedback
        if i % 10 == 0:
            print(f"  Classifying {i+1}/{len(translated_assignees)}...")
        classifications.append(llm_classify(assignee))
        
    # Create classification map (Translated Name -> Parent)
    classification_map = dict(zip(translated_assignees, classifications))
    
    # Apply to DataFrame
    df['Most Likely Parent Company'] = df['assignee_translated'].map(classification_map)
    
    # Filter: Keep only those NOT 'None'
    # Normalize 'None' string just in case
    mask = df['Most Likely Parent Company'].astype(str).str.upper() != 'NONE'
    
    # Print dropped rows
    flagged_df = df[~mask]
    if not flagged_df.empty:
        print(f"\nDropped {len(flagged_df)} rows. Unique dropped assignees:")
        unique_dropped = flagged_df[['assignee', 'assignee_translated', 'Most Likely Parent Company']].drop_duplicates()
        for _, row in unique_dropped.iterrows():
             print(f"  {row['assignee']} -> {row['assignee_translated']} (Classified as: {row['Most Likely Parent Company']})")

    return df[mask].copy()

def clean_text_for_excel(text):
    """Removes illegal characters for Excel."""
    if not isinstance(text, str):
        return text
    # Remove control characters that are not allowed in XML (Excel uses XML)
    # Allow tab, newline, carriage return
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', text)

def main():
    # Construct path to the CSV file
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents.csv")
    # Path to cached translated data
    cached_excel_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents_Translated.xlsx")
    
    if os.path.exists(cached_excel_path):
        print(f"Found cached translated data at: {cached_excel_path}")
        print("Loading cached data...")
        df_filtered = pd.read_excel(cached_excel_path)
        print(f"Loaded {len(df_filtered)} rows from cache.")
        
        # Ensure combined_text exists (it should from preprocess script)
        if 'combined_text' not in df_filtered.columns:
             # Fallback if cache is old/broken
             print("Warning: 'combined_text' not found in cache. Re-creating...")
             df_filtered['combined_text'] = (
                df_filtered['title_translated'].astype(str) + " " + 
                df_filtered['abstract_translated'].astype(str) + " " + 
                df_filtered['claims_processed'].astype(str)
            )
            
    else:
        print(f"Cached data not found. Reading original data from: {csv_path}")
        df = pd.read_csv(csv_path)
        # df = df.head(20) # Uncomment for testing with small subset
        print(f"Initial rows: {len(df)}")
        
        # 1. Translation and Assignee Filtering
        df_filtered = filter_assignees(df)
        print(f"Rows after assignee filtering: {len(df_filtered)}")
        
        # 2. Translate Content
        print("Translating titles and abstracts (sequentially)...")
        
        def process_sequentially(data_list):
            return llm_translate_batch(data_list)

        print("  Translating Titles...")
        df_filtered['title_translated'] = process_sequentially(df_filtered['title'].tolist())
        
        print("  Translating Abstracts...")
        df_filtered['abstract_translated'] = process_sequentially(df_filtered['abstract'].tolist())
        
        # 3. Process Claims (Strip Tags + Translate)
        print("  Processing Claims (Stripping Tags & Translating)...")
        claims = df_filtered['claims'].tolist()
        
        print("    Stripping tags...")
        claims_stripped = [strip_tags(c) for c in claims]
        
        print("    Translating stripped claims...")
        df_filtered['claims_processed'] = process_sequentially(claims_stripped)
        
        # Combine text for embedding
        # We use the TRANSLATED title/abstract and PROCESSED claims
        df_filtered['combined_text'] = (
            df_filtered['title_translated'].astype(str) + " " + 
            df_filtered['abstract_translated'].astype(str) + " " + 
            df_filtered['claims_processed'].astype(str)
        )
    
    # Sort by legal_status to prioritize 'Active'
    df_filtered['is_active'] = df_filtered['legal_status'].astype(str).str.contains('Active', case=False, na=False)
    df_filtered = df_filtered.sort_values(by=['is_active', 'publication_number'], ascending=[False, True])
    
    # Deduplication with Count Tracking
    # Group by combined_text to count duplicates
    duplicate_counts = df_filtered.groupby('combined_text').size().reset_index(name='duplicate_count')
    
    # Drop duplicates on combined_text, keeping first (which is Active if present due to sort)
    df_dedup = df_filtered.drop_duplicates(subset=['combined_text'], keep='first').copy()
    
    # Merge counts back
    df_dedup = df_dedup.merge(duplicate_counts, on='combined_text', how='left')
    
    print(f"Rows after deduplication: {len(df_dedup)}")
    print(f"Total patents represented (including duplicates): {df_dedup['duplicate_count'].sum()}")
    
    # 4. Embedding Generation
    texts_to_embed = df_dedup['combined_text'].tolist()
    titles = df_dedup['title_translated'].tolist()

    print(f"Generating embeddings for {len(texts_to_embed)} patents (no cache)...")
    embeddings = generate_embeddings(texts_to_embed, model="text-embedding-3-small")

    # 5. Clustering (Two-Stage: Core First, then Candidates)
    X = np.array(embeddings)
    if len(X) > 0:
        X_normalized = normalize(X)
        
        print("\n--- Clustering Analysis (HDBSCAN Two-Stage) ---")
        import hdbscan
        import umap
        
        # Split into Core and Candidate
        # We need to map back from X_normalized indices to df_dedup rows
        # df_dedup is aligned with X_normalized
        
        core_mask = df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        X_core = X_normalized[core_mask]
        X_candidate = X_normalized[candidate_mask]
        
        print(f"Core Patents: {len(X_core)}")
        print(f"Candidate Patents: {len(X_candidate)}")
        
        if len(X_core) < 5:
            print("Not enough core patents for clustering. Aborting.")
            return

        # UMAP Dimensionality Reduction
        print("Reducing dimensionality with UMAP...")
        # Fit UMAP on CORE data to define the manifold
        # Fix: Ensure n_components < n_samples
        n_samples = len(X_core)
        n_components = min(500, n_samples - 2) # Use 500 or less if samples are few
        print(f"  UMAP n_components set to: {n_components}")
        
        umap_reducer = umap.UMAP(n_neighbors=15, n_components=n_components, metric='cosine', random_state=42, n_jobs=1)
        X_core_umap = umap_reducer.fit_transform(X_core)
        
        # Transform CANDIDATE data into the same space
        if len(X_candidate) > 0:
            X_candidate_umap = umap_reducer.transform(X_candidate)
        else:
            X_candidate_umap = np.array([])

        # HDBSCAN parameters (Aggressive Tuning)
        min_cluster_size = 7
        min_samples = 1
        print(f"Running HDBSCAN on CORE patents with min_cluster_size={min_cluster_size}, min_samples={min_samples}, method='leaf'...")
        
        # Train on CORE (UMAP-reduced)
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, 
            min_samples=min_samples,
            cluster_selection_method='leaf',
            metric='euclidean', 
            prediction_data=True
        )
        clusterer.fit(X_core_umap)
        
        core_labels = clusterer.labels_
        
        # Predict on CANDIDATES using Cosine Similarity to Core Centroids (Original Embeddings)
        candidate_labels = np.full(len(X_candidate), -1) # Default to noise
        
        if len(X_candidate) > 0 and len(np.unique(core_labels)) > 1: # Need at least one cluster + noise (or just clusters)
            print("Predicting clusters for CANDIDATE patents using Cosine Similarity...")
            
            # 1. Calculate Centroids for each Core Cluster (using Original Embeddings X_core)
            unique_core_labels = set(core_labels)
            if -1 in unique_core_labels:
                unique_core_labels.remove(-1) # Ignore noise for centroids
            
            centroids = {}
            for label in unique_core_labels:
                # Get embeddings for this cluster
                cluster_mask = (core_labels == label)
                cluster_embeddings = X_core[cluster_mask]
                # Calculate mean (centroid)
                centroid = np.mean(cluster_embeddings, axis=0)
                # Normalize centroid (optional but good for cosine)
                centroids[label] = centroid / np.linalg.norm(centroid)
            
            if not centroids:
                print("  No valid core clusters found to compare against.")
            else:
                # 2. Calculate Similarity for each Candidate
                # We can do this in batch: Dot product of Candidate x Centroids.T
                # X_candidate is already normalized. Centroids are normalized.
                # Cosine Similarity = Dot Product
                
                centroid_matrix = np.array(list(centroids.values())) # Shape: (n_clusters, n_features)
                centroid_labels = list(centroids.keys())
                
                # Calculate similarities: (n_candidates, n_features) @ (n_features, n_clusters) -> (n_candidates, n_clusters)
                similarities = np.dot(X_candidate, centroid_matrix.T)
                
                # Find best match
                best_match_indices = np.argmax(similarities, axis=1)
                best_match_scores = np.max(similarities, axis=1)
                
                # 3. Apply Threshold
                SIMILARITY_THRESHOLD = 0.75 # Configurable
                print(f"  Applying similarity threshold: {SIMILARITY_THRESHOLD}")
                
                assigned_count = 0
                for i in range(len(X_candidate)):
                    score = best_match_scores[i]
                    if score >= SIMILARITY_THRESHOLD:
                        # Assign to the cluster
                        cluster_idx = best_match_indices[i]
                        candidate_labels[i] = centroid_labels[cluster_idx]
                        assigned_count += 1
                    # Else remains -1 (Noise/Unrelated)
                
                print(f"  Assigned {assigned_count}/{len(X_candidate)} candidates to clusters based on cosine similarity.")
                print(f"  Dropped {len(X_candidate) - assigned_count} candidates (similarity < {SIMILARITY_THRESHOLD}).")
            
        # Assign labels back to DataFrame
        # Initialize with -1
        final_labels = np.full(len(df_dedup), -1)
        
        # Assign core labels
        final_labels[core_mask] = core_labels
        
        # Assign candidate labels
        final_labels[candidate_mask] = candidate_labels
        
        # Update 'Most Likely Parent Company' for Candidates that got clustered
        # If a candidate is in a valid cluster (>=0), mark as EMERGING_COMPETITOR
        # If -1, mark as UNRELATED (or leave as CANDIDATE/Noise)
        
        # We need to update the dataframe column based on the result
        # This is a bit tricky with boolean indexing on the original df
        
        # Let's reconstruct the labels array aligned with df_dedup
        df_dedup['Cluster ID'] = final_labels
        
        # --- MAPPING BACK TO ALL PATENTS (including duplicates) ---
        print("\n--- Mapping Clusters to All Patents (including duplicates) ---")
        
        # Create a map from combined_text to Cluster ID from df_dedup
        text_to_cluster = dict(zip(df_dedup['combined_text'], df_dedup['Cluster ID']))
        
        # Apply to the original df_filtered (which has all patents)
        # Ensure df_filtered has the same combined_text column
        df_filtered['Cluster ID'] = df_filtered['combined_text'].map(text_to_cluster)
        
        # Fill NaN with -1 (shouldn't be any if logic is correct, but safety first)
        df_filtered['Cluster ID'] = df_filtered['Cluster ID'].fillna(-1).astype(int)
        
        # Update 'Most Likely Parent Company' for Candidates in df_filtered
        def update_status_full(row):
            # If it was originally CANDIDATE
            if row['Most Likely Parent Company'] == 'CANDIDATE':
                # If it got clustered (ID != -1), it's an Emerging Competitor
                if row['Cluster ID'] != -1:
                    return 'EMERGING_COMPETITOR'
                # If it's noise (-1), it remains CANDIDATE (or UNRELATED)
                # User request: "All patents should be included in this, with Candidates included as well."
                return 'CANDIDATE' 
            return row['Most Likely Parent Company']
            
        df_filtered['Most Likely Parent Company'] = df_filtered.apply(update_status_full, axis=1)
        
        # Calculate stats
        # Total Size (All patents)
        cluster_counts_total = df_filtered['Cluster ID'].value_counts()
        # Unique Size (Deduplicated)
        cluster_counts_unique = df_dedup['Cluster ID'].value_counts()
        
        print(f"Final total patent count: {len(df_filtered)}")
        
        # 6. Summarization
        print("\n--- Generating Cluster Summaries ---")
        cluster_summaries = []
        
        unique_labels = sorted(df_filtered['Cluster ID'].unique())
        
        for cluster_id in unique_labels:
            total_size = cluster_counts_total.get(cluster_id, 0)
            unique_size = cluster_counts_unique.get(cluster_id, 0)
            dedup_count = total_size - unique_size
            
            if cluster_id == -1:
                label = "Noise / Outliers"
                summary = "Documents that did not fit well into any specific cluster."
                print(f"Cluster {cluster_id}: {label} (Total: {total_size}, Unique: {unique_size})")
            else:
                # Get titles from the full set (more variety?) or unique set?
                # Unique set is better for summarization to avoid repeating same title
                cluster_titles = df_dedup[df_dedup['Cluster ID'] == cluster_id]['title_translated'].tolist()
                
                # Pick up to 10 titles
                sample_titles = cluster_titles[:10] 
                
                label, summary = llm_summarize_cluster(cluster_id, "\n".join(sample_titles))
                print(f"Cluster {cluster_id}: {label} (Total: {total_size}, Unique: {unique_size})")
            
            cluster_summaries.append({
                "Cluster ID": cluster_id,
                "Label": label,
                "Summary": summary,
                "Total Size": total_size,
                "Unique Size": unique_size,
                "Deduplicated Count": dedup_count
            })
            
        # 7. Strategic Analysis & Saving
        # Save results to Excel
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "patentClusters.xlsx")
        
        # Select relevant columns
        # User requested: publication_number, title, title_translated, abstract, abstract_translated, claims, claims_stripped_translated, assignee, assignee_translated, Most Likely Parent Company, legal_status, Cluster ID
        # Note: 'claims' is original, 'claims_processed' is stripped+translated.
        
        # Ensure columns exist
        if 'claims' not in df_filtered.columns: df_filtered['claims'] = ""
        
        output_columns = [
            'publication_number', 'title', 'title_translated', 'abstract', 'abstract_translated', 
            'claims', 'claims_processed', 'assignee', 'assignee_translated', 
            'Most Likely Parent Company', 'legal_status', 'Cluster ID'
        ]
        
        # Rename claims_processed to claims_stripped_translated for clarity if needed, or just map it
        df_filtered = df_filtered.rename(columns={'claims_processed': 'claims_stripped_translated'})
        output_columns = [c if c != 'claims_processed' else 'claims_stripped_translated' for c in output_columns]
        
        cols_to_save = [c for c in output_columns if c in df_filtered.columns]
        
        print(f"Saving results to {output_path}...")
        
        # Sanitize text columns for Excel
        # Define sanitize function if not exists or use clean_text_for_excel
        for col in cols_to_save:
            if df_filtered[col].dtype == object:
                df_filtered[col] = df_filtered[col].apply(clean_text_for_excel)
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df_filtered[cols_to_save].to_excel(writer, sheet_name='Patents', index=False)
            pd.DataFrame(cluster_summaries).to_excel(writer, sheet_name='Cluster Summaries', index=False)
            # Strategic analysis removed for now as per user request focus, or add back if needed.
            # User didn't explicitly ask for Strategic Analysis in the last prompt, but "Labels and summaries... generated".
            # I'll leave it out to keep it simple unless requested.
            
        print("Done.")

if __name__ == "__main__":
    main()