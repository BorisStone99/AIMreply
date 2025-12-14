import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

class PatentMarketAnalyzer:
    def __init__(self, df):
        """
        Initialize with the processed DataFrame from PatentAnalyzer.
        Expects columns: 'ipc_classification', 'legal_status', 'publication_date', 'Most Likely Parent Company', 'is_active'
        """
        self.df = df.copy()
        self._preprocess_dates()

    def _preprocess_dates(self):
        """Ensures publication_date is datetime and calculates age."""
        # Convert publication_date to datetime, handling errors
        # Try standard format first, then YYYYMMDD
        self.df['publication_date_dt'] = pd.to_datetime(self.df['publication_date'], errors='coerce')
        
        # If NaT remains, try YYYYMMDD format explicitly
        mask = self.df['publication_date_dt'].isna() & self.df['publication_date'].notna()
        if mask.any():
            self.df.loc[mask, 'publication_date_dt'] = pd.to_datetime(self.df.loc[mask, 'publication_date'], format='%Y%m%d', errors='coerce')

        # Calculate Age in Years
        current_year = datetime.now().year
        self.df['patent_age'] = current_year - self.df['publication_date_dt'].dt.year
        
        # Fill NaNs in age with -1 or some indicator if needed, or just drop for age plots
        
    def identify_expiring_opportunities(self, companies=None, threshold_years=18):
        """
        Identifies patents that are near expiry (e.g., > 18 years old).
        These represent potential white space opportunities as protection lapses.
        """
        df_filtered = self.filter_data(companies)
        
        # Filter for patents approaching 20 years
        # Typically patents last 20 years from filing, but publication is close enough for rough estimate
        expiring_mask = (df_filtered['patent_age'] >= threshold_years) & (df_filtered['patent_age'] <= 22)
        
        expiring_df = df_filtered[expiring_mask].copy()
        
        if expiring_df.empty:
            return pd.DataFrame()
            
        # Select relevant columns
        cols = ['publication_id', 'title', 'Most Likely Parent Company', 'patent_age', 'legal_status', 'ipc_classification']
        # Ensure columns exist
        cols = [c for c in cols if c in expiring_df.columns]
        
        return expiring_df[cols].sort_values(by='patent_age', ascending=False)
    def filter_data(self, companies=None):
        """Returns a filtered dataframe based on companies."""
        if companies:
            return self.df[self.df['Most Likely Parent Company'].isin(companies)]
        return self.df

    def analyze_ipc_investment(self, companies=None):
        """
        Analyzes IPC codes to identify investment areas by Section (A-H).
        Returns a Plotly figure and a summary DataFrame.
        """
        df_filtered = self.filter_data(companies)
        
        # IPC Section Descriptions
        ipc_sections = {
            'A': 'A: Human Necessities (Food, Agri, Domestic)',
            'B': 'B: Performing Operations; Transporting',
            'C': 'C: Chemistry; Metallurgy',
            'D': 'D: Textiles; Paper',
            'E': 'E: Fixed Constructions',
            'F': 'F: Mech. Eng.; Lighting; Heating; Weapons',
            'G': 'G: Physics',
            'H': 'H: Electricity'
        }
        
        ipc_list = []
        for idx, row in df_filtered.iterrows():
            raw_ipc = str(row['ipc_classification'])
            if raw_ipc and raw_ipc.lower() != 'nan':
                # Handle multiple IPCs (semicolon separated)
                codes = [c.strip() for c in raw_ipc.split(';')]
                # We only need unique Sections per patent to avoid double counting the same patent in the same section?
                # Or do we want to count every mention? Usually primary or unique sections is better.
                # Let's count unique sections per patent.
                unique_sections = set()
                for code in codes:
                    if code:
                        section = code[0].upper()
                        if section in ipc_sections:
                            unique_sections.add(section)
                            
                for section in unique_sections:
                    ipc_list.append({
                        'Company': row['Most Likely Parent Company'],
                        'IPC_Section': section,
                        'Description': ipc_sections[section]
                    })
                    
        ipc_df = pd.DataFrame(ipc_list)
        
        if ipc_df.empty:
            return None, pd.DataFrame()

        # Group by Section and Company
        ipc_counts = ipc_df.groupby(['Description', 'Company']).size().reset_index(name='Count')
        
        # Sort by Description (A-H)
        ipc_counts = ipc_counts.sort_values(by='Description')

        fig = px.bar(
            ipc_counts,
            x='Description',
            y='Count',
            color='Company',
            title='Investment Areas by IPC Section',
            barmode='group',
            labels={'Description': 'IPC Section', 'Count': 'Number of Patents'},
            hover_data=['Company']
        )
        
        return fig, ipc_counts

    def analyze_legal_status(self, companies=None):
        """
        Analyzes Legal Status (Active, Inactive, Pending, PCT).
        Returns a Plotly figure (Stacked Bar) and metrics.
        """
        df_filtered = self.filter_data(companies)
        
        def clean_status(status):
            if not isinstance(status, str):
                return 'Unknown'
            # Remove brackets and quotes: "['Active']" -> "Active"
            s = status.replace("['", "").replace("']", "").replace('["', '').replace('"]', '')
            
            if 'Active' in s:
                return 'Active'
            if 'Inactive' in s:
                return 'Inactive'
            if 'Pending' in s:
                return 'Pending'
            if 'PCT designated expiration' in s or 'PCT designated period' in s:
                return 'PCT designated expiration'
            return 'Unknown'

        df_filtered['Status_Clean'] = df_filtered['legal_status'].apply(clean_status)
        
        # Filter out Unknown if desired, or keep. Let's keep.
        
        # Group by Company and Status
        status_counts = df_filtered.groupby(['Most Likely Parent Company', 'Status_Clean']).size().reset_index(name='Count')
        
        # Define color map
        color_map = {
            'Active': 'green',
            'Inactive': 'gray',
            'Pending': 'orange',
            'PCT designated expiration': 'blue',
            'Unknown': 'black'
        }
        
        fig = px.bar(
            status_counts,
            x='Most Likely Parent Company',
            y='Count',
            color='Status_Clean',
            title='Legal Status Distribution',
            barmode='stack',
            color_discrete_map=color_map,
            labels={'Status_Clean': 'Legal Status'}
        )
        
        return fig, status_counts

    def analyze_patent_age(self, companies=None):
        """
        Analyzes the age of patents.
        Returns a Plotly figure (Histogram/Box) and metrics.
        """
        df_filtered = self.filter_data(companies)
        df_filtered = df_filtered.dropna(subset=['patent_age'])
        
        # Create a histogram of Age, colored by Status (Active/Inactive)
        # We want to see: Are active patents new? Are inactive ones old?
        
        # Map is_active to string for legend
        df_filtered['Status'] = df_filtered['is_active'].map({True: 'Active', False: 'Inactive'})
        
        fig = px.histogram(
            df_filtered,
            x='patent_age',
            color='Status',
            title='Patent Age Distribution (Active vs Inactive)',
            nbins=20,
            barmode='overlay',
            opacity=0.7,
            labels={'patent_age': 'Age (Years)'},
            color_discrete_map={'Active': 'green', 'Inactive': 'gray'}
        )
        
        # Add average age lines? Maybe too cluttered.
        
        return fig, df_filtered[['patent_age', 'Status', 'Most Likely Parent Company']]
