import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

class PatentGeoAnalyzer:
    def __init__(self, df):
        """
        Initialize with the processed DataFrame.
        Expects columns: 'publication_number', 'Most Likely Parent Company'
        """
        self.df = df.copy()
        self._parse_geography()

    def _parse_geography(self):
        """Parses publication_number to extract Country, Suffix, and DocType."""
        
        def parse_pub_id(pub_id):
            if not isinstance(pub_id, str):
                return 'Unknown', 'Unknown', 'Unknown'
            
            # Country is usually first 2 chars
            country = pub_id[:2]
            
            # Suffix handling
            # A: Application
            # B: Granted
            # U: Utility
            
            suffix = ''
            # Simple heuristic: look at the end
            # Some formats: US20230123A1 -> A1
            # CN123456B -> B
            
            # We need to find the suffix part. Usually after numbers.
            # But let's stick to the user's simple rule: check if A, B, or U is in the suffix.
            
            # Extract last few chars
            last_part = pub_id[-2:]
            
            doc_type = 'Other'
            
            # Check for A (Application)
            if 'A' in last_part or pub_id.endswith('A'):
                doc_type = 'Application (A)'
            # Check for B (Granted)
            elif 'B' in last_part or pub_id.endswith('B'):
                doc_type = 'Granted (B)'
            # Check for U (Utility)
            elif 'U' in last_part or pub_id.endswith('U'):
                doc_type = 'Utility (U)'
                
            return country, last_part, doc_type

        # Apply parsing
        parsed_data = self.df['publication_number'].apply(parse_pub_id)
        self.df['GeoLabel'], self.df['Suffix'], self.df['DocType'] = zip(*parsed_data)

    def analyze_geography(self, companies=None):
        """
        Returns a heatmap figure of Company vs Geography (Count).
        """
        df_filtered = self.df
        if companies:
            df_filtered = self.df[self.df['Most Likely Parent Company'].isin(companies)]
            
        # Target Geos
        interested_geos = [
            'AU', 'CA', 'CN', 'EP', 'GB', 'JP', 'KR', 'MX', 'RU', 'US', 'WO',
            'TW' # Simplified TW
        ]
        
        # Group by Company and GeoLabel
        geo_counts = df_filtered.groupby(['Most Likely Parent Company', 'GeoLabel']).size().reset_index(name='Count')
        
        # Filter to interested geos
        geo_counts = geo_counts[geo_counts['GeoLabel'].isin(interested_geos)]
        
        # Pivot for Heatmap
        heatmap_data = geo_counts.pivot(index='Most Likely Parent Company', columns='GeoLabel', values='Count').fillna(0)
        
        # Ensure all interested geos are present
        for geo in interested_geos:
            if geo not in heatmap_data.columns:
                heatmap_data[geo] = 0
                
        # Reorder columns
        heatmap_data = heatmap_data[interested_geos]
        
        fig = px.imshow(
            heatmap_data,
            labels=dict(x="Geography", y="Company", color="Patent Count"),
            x=heatmap_data.columns,
            y=heatmap_data.index,
            text_auto=True,
            aspect="auto",
            title="Patent Count by Geography"
        )
        
        return fig, heatmap_data

    def identify_white_spaces(self, companies=None):
        """
        Identifies white spaces (low presence) and returns a DataFrame.
        """
        _, heatmap_data = self.analyze_geography(companies)
        
        white_spaces = []
        threshold = 5
        
        for company in heatmap_data.index:
            for geo in heatmap_data.columns:
                count = heatmap_data.loc[company, geo]
                if count < threshold:
                    white_spaces.append({
                        'Company': company,
                        'Geography': geo,
                        'Count': int(count),
                        'Status': 'White Space (< 5)'
                    })
                    
        return pd.DataFrame(white_spaces)
