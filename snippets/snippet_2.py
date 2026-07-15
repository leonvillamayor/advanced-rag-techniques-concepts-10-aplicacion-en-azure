# Definición del índice — la firma cambia, la semántica NO
index_definition = SearchIndex(
    name="salesforce-rag",
    fields=[
        SimpleField(name="row_id", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchField(name="embedding", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True, vector_search_dimensions=1536, vector_search_profile_name="hnsw-1536"),
    ],
    vector_search=VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-1536",
                    parameters=HnswParameters(m=16, ef_construction=400, ef_search=500))],
        profiles=[VectorSearchProfile(name="hnsw-1536", algorithm_configuration_name="hnsw-1536")],
    ),
    semantic_search=SemanticSearch(configurations=[SemanticConfiguration(name="salesforce-hybrid")]),
)