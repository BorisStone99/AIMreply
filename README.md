# OpenAI Quickstart Scripts Documentation

This directory contains a suite of Python scripts and modules for advanced patent analysis using Azure OpenAI, HDBSCAN clustering, and Streamlit.

## Core Application
- **`app.py`**: The main entry point for the interactive Streamlit application. It integrates all analysis modules to provide a dashboard for clustering, visualization, strategic analysis, market insights, and geographic breakdowns.

## Analysis Modules
- **`HDBSCAN_embeddingsv6.py`**: The core engine of the project. Contains the `PatentAnalyzer` class which handles:
    - Data loading and preprocessing (translation, cleaning).
    - Embedding generation using Azure OpenAI.
    - Clustering algorithms: HDBSCAN, Spectral Clustering, K-Means, and Laplacian Eigenmaps.
    - Dimensionality reduction (UMAP, Laplacian Eigenmaps).
    - LLM-based strategic analysis and summarization.
- **`ipc_legal_analysis.py`**: Contains the `PatentMarketAnalyzer` class. Focuses on:
    - IPC (International Patent Classification) investment analysis.
    - Legal status distribution (Active, Inactive, Pending).
    - Patent age analysis and identification of expiring opportunities.
- **`geo_analysis.py`**: Contains the `PatentGeoAnalyzer` class. Focuses on:
    - Geographic distribution of patents (Heatmaps).
    - Identification of "White Space" opportunities (regions with low competitor presence).

## Utility Scripts
- **`preprocess_claims.py`**: A script for batch preprocessing of patent data. It handles translation, tag stripping, and assignee classification. It imports core logic from `HDBSCAN_embeddingsv6.py` to avoid redundancy.
- **`geogPatents.py`**: A standalone script for detailed geographic analysis. It generates CSV reports (`patent_geog_breakdown.csv`, `white_space_opportunities.csv`) and static heatmaps.
- **`verify_analysis.py`**: A diagnostic script to verify that the core analysis classes (`PatentAnalyzer`, `PatentMarketAnalyzer`, `PatentGeoAnalyzer`) are functioning correctly without launching the full web app.
- **`check_data.py`**: A simple utility to inspect raw data files, checking for unique values in columns like `legal_status` and `publication_number`.

## Examples & Legacy
- **`example_embeddings.py` / `example_embeddingsv2.py`**: Scripts demonstrating how to generate embeddings using the Azure OpenAI API.
- **`example_llm.py`**: Script demonstrating basic LLM completion usage.
- **`HDBSCAN_embeddings.py` - `v5.py`**: Previous versions of the core analysis script, kept for reference or backup.
