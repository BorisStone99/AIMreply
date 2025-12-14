"""
Example: Generate embeddings for patent text using Azure OpenAI with advanced filtering, clustering, and LLM summarization.
"""

import os
import re
import time
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from openai import AzureOpenAI
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
from sklearn.preprocessing import normalize

# Set environment variables to avoid threadpoolctl error on some macOS environments
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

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

def llm_translate(text):
    """Translates text to English using GPT-5.1."""
    if not isinstance(text, str):
        return text
    
    # Simple check for non-ASCII characters
    if all(ord(c) < 128 for c in text):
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
    """Translates a list of texts to English using GPT-5.1 in batch."""
    if not texts:
        return []
        
    # Filter out already English/ASCII texts to save tokens
    indices_to_translate = [i for i, t in enumerate(texts) if isinstance(t, str) and not all(ord(c) < 128 for c in t)]
    
    if not indices_to_translate:
        return texts
        
    # Prepare batch
    batch_texts = [texts[i] for i in indices_to_translate]
    
    # Construct prompt
    prompt = "Translate the following texts to English. Return them as a JSON list of strings, preserving order.\n\n"
    prompt += str(batch_texts)
    
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful translator. Return ONLY a valid JSON list of translated strings."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            response_format={"type": "json_object"}
        )
        content = response.choices[0].message.content.strip()
        
        # Parse JSON
        import json
        translated_batch = json.loads(content)
        
        # Handle potential format issues
        if isinstance(translated_batch, dict):
            for key, val in translated_batch.items():
                if isinstance(val, list):
                    translated_batch = val
                    break
        
        if not isinstance(translated_batch, list) or len(translated_batch) != len(batch_texts):
            print("Warning: Batch translation size mismatch or format error. Falling back to original.")
            pass
        else:
            # Update result list
            result = list(texts)
            for i, idx in enumerate(indices_to_translate):
                result[idx] = translated_batch[i]
            return result
            
    except Exception as e:
        print(f"Batch Translation error: {e}")
        return texts
    
    return texts

def llm_classify(assignee):
    """
    Classifies a single assignee into [MARS, GENERAL MILLS, PEPSICO, None] using GPT-5.1.
    """
    if not assignee:
        return "None"
        
    prompt = f"""
    Classify the following company into one of these Parent Companies: [MARS, GENERAL MILLS, PEPSICO].
    
    Rules:
    1. If the company is a subsidiary or brand of one of the parents, return the Parent Company name.
    2. If the company is UNRELATED or has NO direct competition/association, return 'None'.
    3. Be careful with false positives (e.g., 'Mars Wintec' is NOT Mars, return 'None').
    4. Return ONLY the classification string (MARS, GENERAL MILLS, PEPSICO, or None). No JSON, no markdown.
    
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
        classification = response.choices[0].message.content.strip()
        
        # Validate output
        valid_parents = ["MARS", "GENERAL MILLS", "PEPSICO", "NONE"]
        if classification.upper() not in valid_parents:
            # Try to find it in the string
            for vp in valid_parents:
                if vp in classification.upper():
                    return vp
            return "None"
            
        return classification
        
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
        return f"Cluster {cluster_id}", "Error generating summary"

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
    print("Translating titles and abstracts (batch mode)...")
    
    # Batch processing helper
    def process_in_batches(data_list, batch_size=20):
        results = []
        for i in range(0, len(data_list), batch_size):
            batch = data_list[i:i+batch_size]
            print(f"  Processing batch {i//batch_size + 1}/{(len(data_list)+batch_size-1)//batch_size}...")
            translated_batch = llm_translate_batch(batch)
            results.extend(translated_batch)
        return results

    # Translate Title
    titles = df_filtered['title'].tolist()
    df_filtered['title_translated'] = process_in_batches(titles)
    
    # Translate Abstract
    abstracts = df_filtered['abstract'].tolist()
    df_filtered['abstract_translated'] = process_in_batches(abstracts)
    
    # 3. Preprocessing and Deduplication
    # Combine title and abstract
    df_filtered['combined_text'] = df_filtered['title_translated'].astype(str) + " " + df_filtered['abstract_translated'].astype(str)
    
    # Sort by legal_status to prioritize 'Active'
    df_filtered['is_active'] = df_filtered['legal_status'].astype(str).str.contains('Active', case=False, na=False)
    df_filtered = df_filtered.sort_values(by='is_active', ascending=False)
    
    # Drop duplicates on combined_text, keeping first (which is Active if present)
    df_dedup = df_filtered.drop_duplicates(subset=['combined_text'], keep='first')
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

    # 5. Clustering
    X = np.array(embeddings)
    if len(X) > 0:
        X_normalized = normalize(X)
        
        print("\n--- Clustering Analysis ---")
        k = 15
        
        print(f"\nAnalyzing k={k}...")
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_normalized)
        
        inertia = kmeans.inertia_
        sil_score = silhouette_score(X_normalized, labels)
        
        print(f"  Inertia: {inertia:.4f}")
        print(f"  Silhouette Score: {sil_score:.4f}")
        
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  Cluster sizes: {dict(zip(unique, counts))}")
        
        # 6. Summarization
        print("\n--- Generating Cluster Summaries ---")
        cluster_summaries = []
        
        df_dedup['Cluster ID'] = labels
        
        for cluster_id in range(k):
            cluster_titles = df_dedup[df_dedup['Cluster ID'] == cluster_id]['title_translated'].tolist()
            
            # Pick up to 10 titles for the prompt
            sample_titles = cluster_titles[:10] 
            
            label, summary = llm_summarize_cluster(cluster_id, "\n".join(sample_titles))
            print(f"Cluster {cluster_id}: {label} - {summary}")
            
            cluster_summaries.append({
                "Cluster ID": cluster_id,
                "Label": label,
                "Summary": summary,
                "Size": counts[cluster_id]
            })
            
        # Save results to Excel
        output_path = os.path.join(os.path.dirname(__file__), "..", "data", "patentClusters.xlsx")
        
        # Select relevant columns
        output_columns = ['publication_number', 'title', 'title_translated', 'abstract', 'abstract_translated', 'assignee', 'assignee_translated', 'Most Likely Parent Company', 'legal_status', 'Cluster ID']
        cols_to_save = [c for c in output_columns if c in df_dedup.columns]
        
        print(f"Saving results to {output_path}...")
        
        # Sanitize text columns
        for col in cols_to_save:
            if df_dedup[col].dtype == object:
                df_dedup[col] = df_dedup[col].apply(sanitize_text_for_excel)
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df_dedup[cols_to_save].to_excel(writer, sheet_name='Patents', index=False)
            pd.DataFrame(cluster_summaries).to_excel(writer, sheet_name='Cluster Summaries', index=False)
            
        print("Done.")

if __name__ == "__main__":
    main()