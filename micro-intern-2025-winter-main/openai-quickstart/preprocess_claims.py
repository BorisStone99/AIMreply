import os
import re
import time
import pandas as pd
from dotenv import load_dotenv
from openai import AzureOpenAI

# Load environment variables
load_dotenv()

# Load environment variables
load_dotenv()

# Initialise Azure OpenAI client for translation/classification
LLM_MODEL = "gpt-5.1"

from patent_utils import (
    strip_tags, 
    is_english, 
    clean_text_for_excel
)
from HDBSCAN_embeddingsv6 import (
    llm_translate, 
    llm_translate_batch, 
    filter_assignees
)

def main():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents.csv")
    output_path = os.path.join(os.path.dirname(__file__), "..", "data", "AllPatents_Translated.xlsx")
    
    print(f"Reading data from: {csv_path}")
    df = pd.read_csv(csv_path)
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
    
    print("  Processing Claims (Stripping Tags & Translating)...")
    claims = df_filtered['claims'].tolist()
    print("    Stripping tags...")
    claims_stripped = [strip_tags(c) for c in claims]
    print("    Translating stripped claims...")
    df_filtered['claims_processed'] = process_sequentially(claims_stripped)
    
    # Combine text
    df_filtered['combined_text'] = (
        df_filtered['title_translated'].astype(str) + " " + 
        df_filtered['abstract_translated'].astype(str) + " " + 
        df_filtered['claims_processed'].astype(str)
    )
    
    print(f"Saving translated data to: {output_path}")
    
    # Sanitise for Excel
    for col in df_filtered.columns:
        if df_filtered[col].dtype == object:
            df_filtered[col] = df_filtered[col].apply(clean_text_for_excel)
            
    df_filtered.to_excel(output_path, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
