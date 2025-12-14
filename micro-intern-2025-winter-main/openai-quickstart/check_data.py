import pandas as pd
import os

# Load a subset of data to check legal_status values
csv_path = 'data/AllPatents.csv'
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print("Unique Legal Status values:")
    print(df['legal_status'].unique())
    
    # Also check publication_number suffixes for Geo analysis
    print("\nSample Publication Numbers:")
    print(df['publication_number'].head(20))
else:
    print("CSV not found.")
