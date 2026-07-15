"""
ep10 — Azure AI Search como reemplazo 1:1 de OpenSearch.
Misma trinidad, mismos ratios, mismas alarmas — distinto SDK.

Requisitos:
    pip install azure-search-documents azure-openai opencensus-ext-azure
    # Variables de entorno:
    #   AZURE_SEARCH_ENDPOINT      (https://<svc>.search.windows.net)
    #   AZURE_SEARCH_ADMIN_KEY     (admin key o usar DefaultAzureCredential)
    #   AZURE_OPENAI_ENDPOINT
    #   AZURE_OPENAI_KEY
    #   AZURE_EMBED_DEPLOYMENT     (p. ej. "text-embedding-3-large")
    #   APPINSIGHTS_CONNECTION_STRING  (para telemetría trinidad)
"""

from __future__ import annotations

import os
import time
import logging
import hashlib
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    VectorSearchProfile,
    HnswAlgorithmConfiguration,
    SemanticConfiguration,
    SemanticPrioritizedFields,
    SemanticField,
    SemanticSearch,
)
from azure.search.documents.models import VectorizedQuery
from azure.openai import AzureOpenAI

logger = logging.getLogger(__name__)

# --- Constantes de la trinidad del curso (NO renegociar al portar) ----------
EMBED_DIM = 3072           # text-embedding-3-large
STAGE = "Retrieve"         # Stage para dimensión de telemetría
PIPELINE = "rag-azure-ep10"
MODEL_VERSION = "azure-openai/text-embedding-3-large@2024-08"


# ---------------------------------------------------------------------------
# Modelo de chunk (idéntico al que ya vivía en OpenSearch)
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    # Metadatos que se filtran ANTES del k-NN (anti-patrón ep5/6: filter post-kNN)
    source: str
    clause_type: str          # verbatim, narrative, table, ...
    row_id: str | None = None  # Salesforce/Textract mini-chunks
    tokens: int = 0
    embedding: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Construcción del índice — análogo al mapping de OpenSearch
# ---------------------------------------------------------------------------
def build_hybrid_index(index_name: str) -> None:
    """Crea el índice vectorial + BM25 + semántico en Azure AI Search.

    Mismo rol que el mapping híbrido de OpenSearch (ep3):
        - campo `text` (searchable, BM25)
        - campo `embedding` (Collection(Edm.Single), HNSW)
        - filtros OBLIGATORIOS sobre metadatos antes del k-NN
        - semantic ranker opcional (mismo lugar que el reranker cross-encoder)
    """
    endpoint = os.environ["AZURE_SEARCH_ENDPOINT"]
    admin_key = os.environ["AZURE_SEARCH_ADMIN_KEY"]
    index_client = SearchIndexClient(
        endpoint=endpoint,
        credential=AzureKeyCredential(admin_key),
    )

    fields: list[SearchField] = [
        SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True),
        SearchField(name="doc_id", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="text", type=SearchFieldDataType.String, searchable=True),
        # Filtros baratos (cardinalidad baja) — ep5/6: prefilter, jamás postfilter
        SearchField(
            name="source", type=SearchFieldDataType.String,
            filterable=True, facetable=True,
        ),
        SearchField(
            name="clause_type", type=SearchFieldDataType.String,
            filterable=True, facetable=True,
        ),
        SearchField(
            name="row_id", type=SearchFieldDataType.String,
            filterable=True,
        ),
        SearchField(
            name="tokens", type=SearchFieldDataType.Int32, filterable=True,
        ),
        SearchField(
            name="embedding",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBED_DIM,
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    vector_search = VectorSearch(
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw")],
        algorithms=[HnswAlgorithmConfiguration(name="hnsw", kind="hnsw")],
    )

    # Semantic ranker = reranker (ep8 cross-encoder); opcional, mismo slot.
    semantic = SemanticSearch(
        default_configuration_name="semantic-cfg",
        configurations=[
            SemanticConfiguration(
                name="semantic-cfg",
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="doc_id"),
                    content_fields=[SemanticField(field_name="text")],
                ),
            )
        ],
    )

    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=semantic,
    )
    index_client.create_or_update_index(index)
    logger.info("Índice '%s' listo (híbrido + HNSW + semántico)", index_name)


# ---------------------------------------------------------------------------
# Embeddings — Azure OpenAI reemplaza a Bedrock/Titan
# ---------------------------------------------------------------------------
def _embedder() -> AzureOpenAI:
    return AzureOpenAI(
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_KEY"],
        api_version="2024-08-01-preview",
    )


def embed(texts: Sequence[str]) -> list[list[float]]:
    client = _embedder()
    # Batch para no martillar el endpoint (misma higiene que ep2 con Bedrock)
    resp = client.embeddings.create(
        input=list(texts),
        model=os.environ["AZURE_EMBED_DEPLOYMENT"],
    )
    return [item.embedding for item in resp.data]


# ---------------------------------------------------------------------------
# Ingesta — equivalente a _bulk en OpenSearch
# ---------------------------------------------------------------------------
def ingest_chunks(index_name: str, chunks: Iterable[Chunk], *, batch: int = 100) -> int:
    search_client = SearchClient(
        endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        index_name=index_name,
        credential=AzureKeyCredential(os.environ["AZURE_SEARCH_ADMIN_KEY"]),
    )

    buf: list[dict] = []
    total = 0
    chunk_list = list(chunks)

    # Embed en lotes del MISMO batch para reducir round-trips.
    for i in range(0, len(chunk_list), batch):
        window = chunk_list[i:i + batch]
        vectors = embed([c.text for c in window])
        for c, v in zip(window, vectors):
            c.embedding = v
            buf.append({
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "text": c.text,
                "source": c.source,
                "clause_type": c.clause_type,
                "row_id": c.row_id or "",
                "tokens": c.tokens,
                "embedding": v,
            })
        try:
            search_client.upload_documents(documents=buf)
            total += len(buf)
        except HttpResponseError as exc:
            logger.exception("Fallo ingest lote %s: %s", i, exc)
            raise
        buf.clear()

    return total


# ---------------------------------------------------------------------------
# Retrieval híbrido — el CORAZÓN del episodio
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    reranker_score: float | None


def hybrid_retrieve(
    index_name: str,
    query: str,
    *,
    k: int = 5,
    source_filter: Sequence[str] | None = None,
    clause_types: Sequence[str] | None = None,
    use_semantic: bool = True,
) -> list[Hit]:
    """Búsqueda híbrida vector + BM25 con PREFILTRO de metadatos.

    Reglas del curso que NO se renegocian al portar:
        - Filtros de metadatos PRE-kNN (anti-patrón #2 del ep5/6).
        - k pequeño (5-10); el reranker externo decide los finales.
        - Stage=Retrieve para la dimensión de telemetría.
    """
    client = SearchClient(
        endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        index_name=index_name,
        credential=AzureKeyCredential(os.environ["AZURE_SEARCH_ADMIN_KEY"]),
    )

    # Prefiltros — cardinality baja, mismo principio que ep5/6.
    filter_expr: list[str] = []
    if source_filter:
        vals = ",".join(f"'{s}'" for s in source_filter)
        filter_expr.append(f"search.in(source, '{','.join(source_filter)}')")
    if clause_types:
        filter_expr.append(f"search.in(clause_type, '{','.join(clause_types)}')")

    # Vector de la query — misma dimensión que los embeddings de ingesta.
    [q_vec] = embed([query])

    vector_query = VectorizedQuery(
        vector=q_vec,
        k_nearest_neighbors=k * 4,   # sobre-recuperar; reranker decide
        fields="embedding",
    )

    t0 = time.perf_counter()
    results = client.search(
        search_text=query,           # BM25
        vector_queries=[vector_query],
        filter=" and ".join(filter_expr) if filter_expr else None,
        top=k,
        query_type="semantic" if use_semantic else "simple",
        query_language="es-ES",
        semantic_configuration_name="semantic-cfg" if use_semantic else None,
        select=["chunk_id", "doc_id", "text", "source", "clause_type", "row_id"],
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    hits: list[Hit] = []
    for r in results:
        hits.append(Hit(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            text=r["text"],
            score=float(r.get("@search.score", 0.0)),
            reranker_score=(
                float(r["@search.reranker_score"])
                if use_semantic and r.get("@search.reranker_score") is not None
                else None
            ),
        ))

    # Telemetría trinidad: histogram nativo con dims {Stage, Pipeline, ModelVersion}.
    # CloudWatch / App Insights lo agregan sin código custom — p95/p5 salen tal cual.
    logger.info(
        "retrieve.ok k=%d latency_ms=%.2f stage=%s pipeline=%s model=%s",
        len(hits), latency_ms, STAGE, PIPELINE, MODEL_VERSION,
    )
    return hits


# ---------------------------------------------------------------------------
# Demo local — smoke test (no production)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    INDEX = "rag-azure-ep10-demo"
    build_hybrid_index(INDEX)

    seed = [
        Chunk("c1", "contract-7", "La garantía es de 24 meses sobre defectos de fábrica.",
              source="contract_pdf", clause_type="verbatim", tokens=14),
        Chunk("c2", "contract-7", "Cláusula de penalización por incumplimiento del SLA.",
              source="contract_pdf", clause_type="verbatim", tokens=10),
        Chunk("c3", "manual-3", "Para reiniciar el equipo, mantenga pulsado el botón 5 segundos.",
              source="manual", clause_type="narrative", tokens=15),
    ]
    n = ingest_chunks(INDEX, seed)
    print(f"Indexados: {n}")

    # Misma query que en ep3/ep8 — la portabilidad vive en la arquitectura.
    out = hybrid_retrieve(
        INDEX,
        "garantía del producto",
        k=5,
        source_filter=["contract_pdf"],
        use_semantic=True,
    )
    for h in out:
        print(f"{h.chunk_id}  score={h.score:.3f}  rerank={h.reranker_score}")