import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

# Add current directory to path to import HDBSCAN_embeddingsv4
sys.path.append(os.path.dirname(__file__))

from HDBSCAN_embeddingsv6 import PatentAnalyzer
from ipc_legal_analysis import PatentMarketAnalyzer
from geo_analysis import PatentGeoAnalyzer

st.set_page_config(page_title="Patent Clustering Analysis", layout="wide")

st.title("Patent Clustering Analysis with HDBSCAN")

# Sidebar - Configuration
st.sidebar.header("Configuration")

# Data Loading
@st.cache_resource
def get_analyzer():
    analyzer = PatentAnalyzer()
    analyzer.load_and_process_data()
    analyzer.deduplicate()
    analyzer.compute_embeddings()
    return analyzer

try:
    with st.spinner("Loading and processing data..."):
        analyzer = get_analyzer()
    st.sidebar.success("Data Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Clustering Parameters
st.sidebar.subheader("Clustering Parameters")

algorithm = st.sidebar.selectbox("Clustering Algorithm", ["UMAP + HDBSCAN", "Spectral Clustering", "Laplacian + HDBSCAN", "K-Means"])

if algorithm == "UMAP + HDBSCAN":
    if st.sidebar.button("Auto-Tune Parameters (Max DBCV)"):
        with st.spinner("Optimizing hyperparameters..."):
            best_params, best_score = analyzer.optimize_hyperparameters(algorithm)
            st.sidebar.success(f"Best DBCV: {best_score:.4f}")
            st.session_state['min_cluster_size'] = best_params['min_cluster_size']
            st.session_state['min_samples'] = best_params['min_samples']
            
    min_cluster_size = st.sidebar.slider("Min Cluster Size", 2, 50, st.session_state.get('min_cluster_size', 10))
    min_samples = st.sidebar.slider("Min Samples", 1, 50, st.session_state.get('min_samples', 5))
    
    st.sidebar.subheader("UMAP Parameters")
    umap_neighbors = st.sidebar.slider("UMAP Neighbors", 2, 100, 30)
    max_components = min(500, len(analyzer.embeddings) - 2) if analyzer.embeddings else 50
    umap_components = st.sidebar.slider("UMAP Components", 2, max_components, min(max_components, 50))

elif algorithm == "Spectral Clustering":
    if st.sidebar.button("Auto-Tune Parameters (Max Silhouette)"):
        with st.spinner("Optimizing hyperparameters..."):
            best_params, best_score = analyzer.optimize_hyperparameters(algorithm)
            st.sidebar.success(f"Best Silhouette: {best_score:.4f}")
            st.session_state['n_clusters'] = best_params['n_clusters']

    n_clusters = st.sidebar.slider("Number of Clusters", 2, 30, st.session_state.get('n_clusters', 12))

elif algorithm == "Laplacian + HDBSCAN":
    if st.sidebar.button("Auto-Tune Parameters (Max DBCV)"):
        with st.spinner("Optimizing hyperparameters..."):
            best_params, best_score = analyzer.optimize_hyperparameters(algorithm)
            st.sidebar.success(f"Best DBCV: {best_score:.4f}")
            st.session_state['min_cluster_size_lap'] = best_params['min_cluster_size']
            st.session_state['min_samples_lap'] = best_params['min_samples']

    min_cluster_size = st.sidebar.slider("Min Cluster Size", 2, 50, st.session_state.get('min_cluster_size_lap', 10))
    min_samples = st.sidebar.slider("Min Samples", 1, 50, st.session_state.get('min_samples_lap', 5))

elif algorithm == "K-Means":
    if st.sidebar.button("Auto-Tune Parameters (Max Silhouette)"):
        with st.spinner("Optimizing hyperparameters..."):
            best_params, best_score = analyzer.optimize_hyperparameters(algorithm)
            st.sidebar.success(f"Best Silhouette: {best_score:.4f}")
            st.session_state['n_clusters_kmeans'] = best_params['n_clusters']

    n_clusters = st.sidebar.slider("Number of Clusters (k)", 2, 30, st.session_state.get('n_clusters_kmeans', 8))

run_clustering = st.sidebar.button("Run Clustering")

# Main Content
if run_clustering or analyzer.clusterer is None:
    with st.spinner(f"Running {algorithm}..."):
        if algorithm == "UMAP + HDBSCAN":
            analyzer.run_clustering(
                min_cluster_size=min_cluster_size, 
                min_samples=min_samples,
                umap_neighbors=umap_neighbors,
                umap_components=umap_components
            )
        elif algorithm == "Spectral Clustering":
            analyzer.run_spectral_clustering(n_clusters=n_clusters)
        elif algorithm == "Laplacian + HDBSCAN":
            analyzer.run_laplacian_hdbscan(
                min_cluster_size=min_cluster_size,
                min_samples=min_samples
            )
        elif algorithm == "K-Means":
            analyzer.run_kmeans(n_clusters=n_clusters)

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Visualization", "Metrics", "Cluster Explorer", "Strategic Analysis", "Method Comparison", "Market Analysis", "Geographic Analysis"])

with tab1:
    st.header("Clusters in UMAP Space")
    
    if analyzer.X_core_umap is not None:

        # Create full coordinate array initialized with NaNs
        n_dims = analyzer.X_core_umap.shape[1] if len(analyzer.X_core_umap) > 0 else 2
        umap_coords = np.full((len(analyzer.df_dedup), n_dims), np.nan)
        
        core_mask = analyzer.df_dedup['Most Likely Parent Company'].isin(['MARS', 'GENERAL MILLS', 'PEPSICO'])
        candidate_mask = analyzer.df_dedup['Most Likely Parent Company'] == 'CANDIDATE'
        
        if len(analyzer.X_core_umap) > 0:
            umap_coords[core_mask] = analyzer.X_core_umap
            
        if len(analyzer.X_candidate_umap) > 0:
            # Handle case where candidate UMAP might have different dimensions (unlikely if transformed correctly)
            # But ensure we only assign if dimensions match
            if analyzer.X_candidate_umap.shape[1] == n_dims:
                umap_coords[candidate_mask] = analyzer.X_candidate_umap
            
        # Create plotting dataframe
        plot_df = analyzer.df_dedup.copy()
        plot_df['UMAP_1'] = umap_coords[:, 0]
        plot_df['UMAP_2'] = umap_coords[:, 1]
        
        # Filter out rows with no coordinates (shouldn't happen if logic is correct)
        plot_df = plot_df.dropna(subset=['UMAP_1', 'UMAP_2'])
        
        # Add hover info
        plot_df['Hover_Title'] = plot_df['title_translated'].str.slice(0, 50) + "..."
        
        fig = px.scatter(
            plot_df, 
            x='UMAP_1', 
            y='UMAP_2', 
            color='Cluster ID',
            hover_data=['Hover_Title', 'assignee_translated', 'Most Likely Parent Company'],
            title=f"UMAP Projection (DBCV: {analyzer.dbcv_score:.4f})",
            color_continuous_scale=px.colors.qualitative.G10
        )
        
        # Update layout for better look
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(height=700)
        
        st.plotly_chart(fig, width='stretch')
    else:
        st.warning("No clustering results to display.")

with tab2:
    st.header("Clustering Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("DBCV Score", f"{analyzer.dbcv_score:.4f}")
        
    with col2:
        n_clusters = len(analyzer.df_dedup['Cluster ID'].unique()) - (1 if -1 in analyzer.df_dedup['Cluster ID'].values else 0)
        st.metric("Number of Clusters", n_clusters)
        
    with col3:
        noise_count = (analyzer.df_dedup['Cluster ID'] == -1).sum()
        total_count = len(analyzer.df_dedup)
        noise_ratio = noise_count / total_count if total_count > 0 else 0
        st.metric("Noise Ratio", f"{noise_ratio:.2%}")
        
    st.subheader("Cluster Sizes")
    cluster_counts = analyzer.df_dedup['Cluster ID'].value_counts().sort_index()
    st.bar_chart(cluster_counts)

with tab3:
    st.header("Cluster Explorer")
    
    unique_clusters = sorted(analyzer.df_dedup['Cluster ID'].unique())
    selected_cluster = st.selectbox("Select Cluster ID", unique_clusters)
    
    cluster_data = analyzer.df_dedup[analyzer.df_dedup['Cluster ID'] == selected_cluster]
    
    st.write(f"**Cluster {selected_cluster}** contains {len(cluster_data)} patents.")
    
    if st.button("Generate LLM Summary for this Cluster"):
        with st.spinner("Generating Summary..."):
            titles = cluster_data['title_translated'].head(10).tolist()
            from HDBSCAN_embeddingsv5 import llm_summarize_cluster
            label, summary = llm_summarize_cluster(selected_cluster, "\n".join(titles))
            st.success("Summary Generated")
            st.markdown(f"**Label:** {label}")
            st.markdown(f"**Summary:** {summary}")
            
    st.dataframe(cluster_data[['publication_number', 'title_translated', 'assignee_translated', 'Most Likely Parent Company', 'is_active']])

with tab4:
    st.header("Strategic Analysis")
    st.info("This feature requires generating summaries for all clusters first.")
    
    if st.button("Generate Full Strategic Analysis"):
        with st.spinner("Generating summaries for all clusters and running analysis... This may take a while."):
            summaries = analyzer.generate_summaries()
            
            # Identify emerging competitors
           
            candidates_in_clusters = analyzer.df_dedup[
                (analyzer.df_dedup['Most Likely Parent Company'] == 'CANDIDATE') & 
                (analyzer.df_dedup['Cluster ID'] != -1)
            ]
            emerging_competitors = candidates_in_clusters['assignee_translated'].unique().tolist()
            
            from HDBSCAN_embeddingsv5 import llm_strategic_analysis
            report = llm_strategic_analysis(summaries, emerging_competitors)
            
            st.markdown("## Strategic Report")
            st.markdown(report)

with tab5:
    st.header("Method Comparison")
    st.write("Compare the effectiveness of different clustering algorithms.")
    
    if st.button("Run Comparison"):
        with st.spinner("Running all methods... This may take a minute."):
            comparison_df = analyzer.compare_clustering_methods()
            st.dataframe(comparison_df)
            
            # Highlight best score
            best_dbcv = comparison_df[comparison_df['DBCV'] != 'N/A']['DBCV'].max()
            best_sil = comparison_df['Silhouette'].max()
            
            st.success(f"Best Silhouette Score: {best_sil:.4f}")
            if not np.isnan(best_dbcv):
                st.success(f"Best DBCV Score: {best_dbcv:.4f}")

with tab6:
    st.header("Market Analysis: IPC, Legal Status & Age")
    
    # Initialize Market Analyzer with the full filtered dataset (to capture all patents, not just unique inventions)
    # We use df_filtered to see the full global footprint.
    market_analyzer = PatentMarketAnalyzer(analyzer.df_filtered)
    
    # Controls
    col1, col2 = st.columns(2)
    with col1:
        all_companies = sorted(analyzer.df_filtered['Most Likely Parent Company'].unique())
        selected_companies = st.multiselect("Filter by Company", all_companies, default=all_companies)
    
    if not selected_companies:
        st.warning("Please select at least one company.")
    else:
        # 1. IPC Investment
        st.subheader("Investment Areas (IPC Classification)")
        fig_ipc, df_ipc = market_analyzer.analyze_ipc_investment(companies=selected_companies)
        if fig_ipc:
            st.plotly_chart(fig_ipc, use_container_width=True)
            with st.expander("View IPC Data"):
                st.dataframe(df_ipc)
        else:
            st.info("No IPC data available for selection.")
            
        # 2. Legal Status
        st.subheader("Legal Status Overview")
        fig_legal, df_legal = market_analyzer.analyze_legal_status(companies=selected_companies)
        st.plotly_chart(fig_legal, use_container_width=True)
        
        # 3. Patent Age
        st.subheader("Patent Age Distribution")
        fig_age, df_age = market_analyzer.analyze_patent_age(companies=selected_companies)
        st.plotly_chart(fig_age, use_container_width=True)
        
        st.markdown("---")
        st.markdown("**Note:** 'Age' is calculated from the Publication Date to the current year.")
        
        # 4. Expiring Opportunities
        st.subheader("Potential White Space Opportunities (Near Expiry)")
        st.write("Patents aged 18-22 years, potentially nearing expiry and opening market space.")
        
        expiring_df = market_analyzer.identify_expiring_opportunities(companies=selected_companies)
        
        if not expiring_df.empty:
            st.dataframe(expiring_df)
        else:
            st.info("No patents found nearing expiry (18-22 years old) for selected companies.")

with tab7:
    st.header("Geographic Analysis")
    
    # Initialize Geo Analyzer
    geo_analyzer = PatentGeoAnalyzer(analyzer.df_filtered)
    
    # Controls
    col1, col2 = st.columns(2)
    with col1:
        geo_companies = sorted(analyzer.df_filtered['Most Likely Parent Company'].unique())
        selected_geo_companies = st.multiselect("Filter by Company (Geo)", geo_companies, default=geo_companies, key='geo_company_filter')
        
    if not selected_geo_companies:
        st.warning("Please select at least one company.")
    else:
        # 1. Heatmap
        st.subheader("Patent Count by Geography")
        fig_geo, heatmap_data = geo_analyzer.analyze_geography(companies=selected_geo_companies)
        st.plotly_chart(fig_geo, use_container_width=True)
        
        # 2. White Space Opportunities
        st.subheader("White Space Opportunities (< 5 Patents)")
        white_spaces = geo_analyzer.identify_white_spaces(companies=selected_geo_companies)
        
        if not white_spaces.empty:
            st.dataframe(white_spaces)
            
            # Highlight Prime Targets (where ALL selected companies have low presence)
            st.markdown("### Potential Opportunities")
            for idx, row in white_spaces.iterrows():
                st.write(f"- **{row['Company']}** has low presence in **{row['Geography']}** ({row['Count']} patents).")
        else:
            st.success("No significant white spaces found (all selected companies have > 5 patents in target regions).")


