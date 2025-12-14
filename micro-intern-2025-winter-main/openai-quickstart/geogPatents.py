import pandas as pd
import re
from patent_utils import parse_pub_id

def analyze_patents(file_path):
    """
    Analyzes patent data to identify white space opportunities.
    """
    print(f"Loading data from {file_path}...")
    try:
        df = pd.read_excel(file_path)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    # Filter for target companies
    target_companies = ['MARS', 'GENERAL MILLS', 'PEPSICO']
    print(f"Filtering for companies: {target_companies}")
    df_filtered = df[df['Most Likely Parent Company'].isin(target_companies)].copy()
    
    if df_filtered.empty:
        print("No records found for target companies.")
        return

    print(f"Found {len(df_filtered)} records.")

    # Helper function to parse publication ID
    # parse_pub_id is imported from patent_utils

    # Apply parsing
    print("Parsing Publication IDs...")
    parsed_data = df_filtered['publication_number'].apply(parse_pub_id)
    df_filtered['GeoLabel'], df_filtered['Suffix'], df_filtered['DocType'] = zip(*parsed_data)

    # Filter for specific countries of interest + Taiwan variants
    # AU, CA, CN, EP, GB, JP, KR, MX, RU, US, WO, TW, TWI, TWM
    interested_geos = [
        'AU', 'CA', 'CN', 'EP', 'GB', 'JP', 'KR', 'MX', 'RU', 'US', 'WO',
        'TW', 'TWI', 'TWM'
    ]
    
    # Group by Company and GeoLabel
    geo_counts = df_filtered.groupby(['Most Likely Parent Company', 'GeoLabel']).size().unstack(fill_value=0)
    
    # Ensure all interested geos are in the columns
    for geo in interested_geos:
        if geo not in geo_counts.columns:
            geo_counts[geo] = 0
            
    # Reorder columns
    geo_counts = geo_counts[interested_geos]
    
    print("\n--- Patent Counts by Company and Geography ---")
    print(geo_counts)
    
    # White Space Analysis
    # Identify (Company, Geo) pairs with 0 or low count (e.g., < 5)
    print("\n--- White Space Opportunities (Low Presence < 5 patents) ---")
    white_spaces = []
    for company in geo_counts.index:
        for geo in geo_counts.columns:
            count = geo_counts.loc[company, geo]
            if count < 5:
                white_spaces.append({'Company': company, 'Geography': geo, 'Count': count})
                print(f"{company} has low presence in {geo} (Count: {count})")

    # IPC Analysis
    ipc_summary = []
    for geo in interested_geos:
        geo_df = df_filtered[df_filtered['GeoLabel'] == geo]
        if geo_df.empty:
            continue
        
        # Split IPCs if they are comma separated or similar? Assuming single or primary for now, or just taking the column as is
        # If 'ipc_classification' contains multiple, we might need to explode. Let's assume simple for now or take first.
        all_ipcs = []
        for ipcs in geo_df['ipc_classification'].dropna():
            # Assuming format like "A23G9/22; A23G9/28"
            if isinstance(ipcs, str):
                parts = [p.strip() for p in ipcs.split(';')]
                all_ipcs.extend(parts)
        
        if all_ipcs:
            top_ipcs = pd.Series(all_ipcs).value_counts().head(3)
            top_ipc_str = ", ".join([f"{ipc}({cnt})" for ipc, cnt in top_ipcs.items()])
            ipc_summary.append({'Geography': geo, 'Top_IPCs': top_ipc_str})
        else:
            ipc_summary.append({'Geography': geo, 'Top_IPCs': 'None'})

    ipc_df = pd.DataFrame(ipc_summary)
    print(ipc_df)

    # Save detailed report
    output_file = 'patent_geog_breakdown.csv'
    geo_counts.to_csv(output_file)
    print(f"\nBreakdown saved to {output_file}")
    
    # Also save the white space list
    ws_df = pd.DataFrame(white_spaces)
    ws_file = 'white_space_opportunities.csv'
    ws_df.to_csv(ws_file, index=False)
    print(f"White space opportunities saved to {ws_file}")

    # --- Heatmap Generation ---
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(geo_counts, annot=True, fmt='d', cmap='YlGnBu', linewidths=.5)
        plt.title('Patent Count Heatmap: Company vs Geography')
        plt.tight_layout()
        heatmap_file = 'patent_heatmap.png'
        plt.savefig(heatmap_file)
        print(f"\nHeatmap saved to {heatmap_file}")
    except ImportError:
        print("\n[WARNING] seaborn or matplotlib not found. Skipping heatmap generation.")
    except Exception as e:
        print(f"\n[ERROR] Could not generate heatmap: {e}")

    # --- Investment Recommendations ---
    print("\n--- Investment Recommendations for Nestle ---")
    recommendations = []
    
    # 1. Prime Targets: Where ALL competitors have low presence (< 5)
    prime_targets = []
    for geo in geo_counts.columns:
        if (geo_counts[geo] < 5).all():
            prime_targets.append(geo)
            
    if prime_targets:
        rec = f"PRIME TARGETS: Consider investing in {', '.join(prime_targets)}. All major competitors (Mars, General Mills, PepsiCo) have very low patent presence here."
        recommendations.append(rec)
        print(f"\n[PRIME] {rec}")
    
    # 2. Competitive Gaps: Specific opportunities where one or more are weak
    ws_by_country = {}
    for item in white_spaces:
        geo = item['Geography']
        if geo not in ws_by_country:
            ws_by_country[geo] = []
        ws_by_country[geo].append(item['Company'])
        
    for geo, companies in ws_by_country.items():
        if geo in prime_targets:
            continue # Already covered
        
        missing_str = ", ".join(companies)
        rec = f"OPPORTUNITY in {geo}: Competitors with low presence: {missing_str}. Potential to capture market share."
        recommendations.append(rec)
        print(f"[GAP] {rec}")

    if not recommendations:
        print("No clear white space recommendations found based on current thresholds.")


if __name__ == "__main__":
    file_path = 'data/AllPatents_Translated.xlsx'
    analyze_patents(file_path)
