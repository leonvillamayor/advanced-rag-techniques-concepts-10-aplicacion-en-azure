# SDK azure-ai-documentintelligence
client = DocumentIntelligenceClient(endpoint, credential)
poller = client.begin_analyze_document(
    "prebuilt-layout",
    AnalyzeDocumentRequest(url_source=doc_url),
)
result = poller.result()

chunks = []
for t_idx, table in enumerate(result.tables):
    for cell in table.cells:
        mini_chunk_id = f"p{page}-t{t_idx}-r{cell.row_index}-c{cell.column_index}"
        chunks.append({
            "id": mini_chunk_id,
            "content": cell.content,
            "metadata": {
                "page": page,
                "table": t_idx,
                "row": cell.row_index,
                "col": cell.column_index,
            },
        })