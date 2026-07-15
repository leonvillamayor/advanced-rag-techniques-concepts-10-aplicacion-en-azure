results = search_client.search(
    search_text="cláusula de penalización por incumplimiento",   # BM25
    vector_queries=[VectorizedQuery(vector=emb, k_nearest_neighbors=50, fields="embedding")],
    filter="source eq 'salesforce' and row_id eq 'R-7421'",     # OData pre-kNN
    query_type=QueryType.SEMANTIC,
    semantic_configuration_name="salesforce-hybrid",
    top=5,
)