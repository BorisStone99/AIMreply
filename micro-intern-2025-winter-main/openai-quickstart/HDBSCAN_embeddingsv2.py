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
from sklearn.preprocessing import normalize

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

# Configurable Competitors List (Parent -> Subsidiaries) - Kept for reference/prompt context if needed
COMPETITORS = {
    "MARS": ["MARS", "WRIGLEY", "ROYAL CANIN", "BANFIELD", "VCA", "EUKANUBA", "PEDIGREE", "WHISKAS", "瑪氏", "マース"],
    "GENERAL MILLS": ["GENERAL MILLS", "YOPLAIT", "PILLSBURY", "BETTY CROCKER", "HAAGEN-DAZS", "BLUE BUFFALO", "NATURE VALLEY", "湾仔码头", "ジェネラル・ミルズ"],
    "PEPSICO": ["PEPSICO", "FRITO-LAY", "GATORADE", "TROPICANA", "QUAKER OATS", "SODASTREAM", "百事", "ペプシ"]
}
LLM_MODEL = "gpt-5.1"

def is_english(text):
    """Checks if text is likely English (ASCII + common punctuation)."""
    if not isinstance(text, str):
        return False
    try:
        # Allow a small fraction of non-ASCII (e.g. smart quotes, copyright symbol)
        # But mostly ASCII.
        # Simple heuristic: if > 95% characters are ASCII, assume English/Safe.
        ascii_chars = sum(1 for c in text if ord(c) < 128)
        return (ascii_chars / len(text)) > 0.95
    except:
        return False

def llm_translate(text):
    """Translates text to English using GPT-5.1."""
    if not isinstance(text, str):
        return text
    
    # Optimization: Skip if already English
    if is_english(text):
        return text

    try:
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
        print(f"LLM Translation error for '{text}': {e}")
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



def sanitize_text_for_excel(text):
    """Removes illegal characters for Excel."""
    if not isinstance(text, str):
        return text
    # Remove control characters that are not allowed in XML (Excel uses XML)
    # Allow tab, newline, carriage return
    return re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', text)

def main():
    # Construct path to the CSV file
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents.csv")
    print(f"Reading data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    print(f"Initial rows: {len(df)}")
    
    # 1. Translation and Assignee Filtering
    df_filtered = filter_assignees(df)
    print(f"Rows after assignee filtering: {len(df_filtered)}")
    
    # 2. Translate Content (Title/Abstract)
    print("Translating titles and abstracts (sequentially)...")
    
    # Helper to process sequentially
    def process_sequentially(data_list):
        return llm_translate_batch(data_list)

    # Translate Title
    titles = df_filtered['title'].tolist()
    print("  Translating Titles...")
    df_filtered['title_translated'] = process_sequentially(titles)
    
    # Translate Abstract
    abstracts = df_filtered['abstract'].tolist()
    print("  Translating Abstracts...")
    df_filtered['abstract_translated'] = process_sequentially(abstracts)
    
    # 3. Preprocessing and Deduplication
    # Combine title and abstract
    df_filtered['combined_text'] = df_filtered['title_translated'].astype(str) + " " + df_filtered['abstract_translated'].astype(str)
    
    # Sort by legal_status to prioritize 'Active'
    df_filtered['is_active'] = df_filtered['legal_status'].astype(str).str.contains('Active', case=False, na=False)
    df_filtered = df_filtered.sort_values(by='is_active', ascending=False)
    
    # Drop duplicates on combined_text, keeping first (which is Active if present)
    df_dedup = df_filtered.drop_duplicates(subset=['combined_text'], keep='first').copy()
    # Drop duplicates on publication_number to keep same text if it's a different patent (e.g. different country)
    df_dedup = df_filtered.drop_duplicates(subset=['publication_number'], keep='first').copy()
    print(f"Rows after deduplication: {len(df_dedup)}")
    
    # 4. Embedding Generation
    texts_to_embed = df_dedup['combined_text'].tolist()
    titles = df_dedup['title_translated'].tolist()
    
    if not texts_to_embed:
        print("No texts to embed after filtering.")
        return

    print(f"Generating embeddings for {len(texts_to_embed)} patents (no cache)...")
    embeddings = []
    
    try:
        response = client.embeddings.create(
            input=texts_to_embed,
            model="text-embedding-3-small",
        )
        embeddings = [item.embedding for item in response.data]
    except Exception as e:
        print(f"Error generating embeddings: {e}")
        return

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
        # Increased to 500 components as requested for higher fidelity
        umap_reducer = umap.UMAP(n_neighbors=15, n_components=500, metric='cosine', random_state=42, n_jobs=1)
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
        
        # Predict on CANDIDATES (using UMAP-reduced data)
        candidate_labels = np.full(len(X_candidate), -1) # Default to noise
        if len(X_candidate) > 0:
            print("Predicting clusters for CANDIDATE patents...")
            test_labels, strengths = hdbscan.approximate_predict(clusterer, X_candidate_umap)
            candidate_labels = test_labels
            
            # Filter by strength
            # If strength is low, it means the point is far from the cluster core
            # We set label to -1 (noise/unrelated) if strength < 0.1 (adjustable threshold)
            strength_threshold = 0.1
            low_confidence_mask = strengths < strength_threshold
            candidate_labels[low_confidence_mask] = -1
            
            print(f"  Dropped {np.sum(low_confidence_mask)} candidates due to low similarity (strength < {strength_threshold}).")
            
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
        
        # Update status for candidates
        def update_candidate_status(row):
            if row['Most Likely Parent Company'] == 'CANDIDATE':
                if row['Cluster ID'] != -1:
                    return 'EMERGING_COMPETITOR'
                else:
                    return 'UNRELATED'
            return row['Most Likely Parent Company']
            
        df_dedup['Most Likely Parent Company'] = df_dedup.apply(update_candidate_status, axis=1)
        
        # Filter out UNRELATED for final output (optional, user said "if not don’t include in model")
        # So we drop UNRELATED
        df_final = df_dedup[df_dedup['Most Likely Parent Company'] != 'UNRELATED'].copy()
        
        print(f"Final patent count after dropping unrelated candidates: {len(df_final)}")
        
        # Recalculate metrics on final set
        labels = df_final['Cluster ID'].values
        # We need X_normalized for the final set to calculate silhouette
        # But X_normalized was for the full set.
        # Let's just use the labels we have.
        
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        print(f"  Number of clusters found: {n_clusters}")
        print(f"  Number of noise points: {np.sum(labels == -1)}")
        
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  Cluster sizes: {dict(zip(unique, counts))}")
        
        # 6. Summarization
        print("\n--- Generating Cluster Summaries ---")
        cluster_summaries = []
        
        # Sort unique labels to have -1 first (or last), usually -1 is first in sorted unique
        for cluster_id in sorted(unique):
            count = counts[np.where(unique == cluster_id)[0][0]]
            
            if cluster_id == -1:
                label = "Noise / Outliers"
                summary = "Documents that did not fit well into any specific cluster."
                print(f"Cluster {cluster_id}: {label} - {summary}")
            else:
                cluster_titles = df_final[df_final['Cluster ID'] == cluster_id]['title_translated'].tolist()
                
                # Pick up to 10 titles for the prompt
                sample_titles = cluster_titles[:10] 
                
                label, summary = llm_summarize_cluster(cluster_id, "\n".join(sample_titles))
                print(f"Cluster {cluster_id}: {label} - {summary}")
            
            cluster_summaries.append({
                "Cluster ID": cluster_id,
                "Label": label,
                "Summary": summary,
                "Size": count
            })
            
        # 7. Strategic Analysis
        print("\n--- Generating Strategic Analysis for Nestle ---")
        # Extract emerging competitors from the dataframe
        emerging_competitors = df_final[df_final['Most Likely Parent Company'] == 'EMERGING_COMPETITOR']['assignee_translated'].unique().tolist()
        print(f"Found {len(emerging_competitors)} emerging competitors.")
        
        strategic_report = llm_strategic_analysis(cluster_summaries, emerging_competitors)
        print("\nStrategic Report Generated.")
        
        # Save results to Excel
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "patentClusters.xlsx")
        
        # Select relevant columns
        output_columns = ['publication_number', 'title', 'title_translated', 'abstract', 'abstract_translated', 'assignee', 'assignee_translated', 'Most Likely Parent Company', 'legal_status', 'Cluster ID']
        cols_to_save = [c for c in output_columns if c in df_final.columns]
        
        print(f"Saving results to {output_path}...")
        
        # Sanitize text columns
        for col in cols_to_save:
            if df_final[col].dtype == object:
                df_final[col] = df_final[col].apply(sanitize_text_for_excel)
        
        # Create Strategic Analysis DataFrame
        strategic_df = pd.DataFrame([{"Report": strategic_report}])
        emerging_df = pd.DataFrame({"Emerging Competitors": emerging_competitors})
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df_final[cols_to_save].to_excel(writer, sheet_name='Patents', index=False)
            pd.DataFrame(cluster_summaries).to_excel(writer, sheet_name='Cluster Summaries', index=False)
            strategic_df.to_excel(writer, sheet_name='Strategic Analysis', index=False)
            emerging_df.to_excel(writer, sheet_name='Emerging Competitors', index=False)
            
        print("Done.")

if __name__ == "__main__":
    main()