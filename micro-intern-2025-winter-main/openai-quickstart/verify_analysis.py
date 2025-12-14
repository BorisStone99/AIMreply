import sys
import os
import pandas as pd

# Add current directory to path
sys.path.append(os.path.dirname(__file__))

from HDBSCAN_embeddingsv6 import PatentAnalyzer
from ipc_legal_analysis import PatentMarketAnalyzer
from geo_analysis import PatentGeoAnalyzer

def verify():
    print("Initializing PatentAnalyzer...")
    analyzer = PatentAnalyzer()
    analyzer.load_and_process_data()
    
    print(f"Data loaded. Rows: {len(analyzer.df_filtered)}")
    
    # 1. Market Analysis Verification
    print("\n--- Verifying Market Analysis ---")
    market_analyzer = PatentMarketAnalyzer(analyzer.df_filtered)
    
    print("Testing analyze_ipc_investment (Sections A-H)...")
    fig_ipc, df_ipc = market_analyzer.analyze_ipc_investment()
    print(f"IPC Analysis returned dataframe with shape: {df_ipc.shape}")
    if not df_ipc.empty:
        print("Sample IPC Data:")
        print(df_ipc.head())
        
    print("Testing analyze_legal_status (New Categories)...")
    fig_legal, df_legal = market_analyzer.analyze_legal_status()
    print(f"Legal Status Analysis returned dataframe with shape: {df_legal.shape}")
    if not df_legal.empty:
        print("Sample Legal Data:")
        print(df_legal.head())

    # 2. Geo Analysis Verification
    print("\n--- Verifying Geo Analysis ---")
    geo_analyzer = PatentGeoAnalyzer(analyzer.df_filtered)
    
    print("Testing analyze_geography...")
    fig_geo, heatmap_data = geo_analyzer.analyze_geography()
    print(f"Geo Analysis returned heatmap data with shape: {heatmap_data.shape}")
    print("Sample Heatmap Data:")
    print(heatmap_data.head())
    
    print("Testing identify_white_spaces...")
    white_spaces = geo_analyzer.identify_white_spaces()
    print(f"Found {len(white_spaces)} white spaces.")
    if not white_spaces.empty:
        print("Sample White Spaces:")
        print(white_spaces.head())
        
    print("\nVerification Complete.")

if __name__ == "__main__":
    verify()
