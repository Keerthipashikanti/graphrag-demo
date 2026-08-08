import logging

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

from app.config import settings

logger = logging.getLogger(__name__)


def _coerce_int(value: object, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


class SearchService:
    def __init__(self) -> None:
        credential = AzureKeyCredential(settings.azure_search_key)
        self.index_name = settings.azure_search_index_name
        self.index_client = SearchIndexClient(
            endpoint=settings.azure_search_endpoint,
            credential=credential,
        )
        self.search_client = SearchClient(
            endpoint=settings.azure_search_endpoint,
            index_name=self.index_name,
            credential=credential,
        )

    def ping(self) -> bool:
        try:
            _ = list(self.index_client.list_index_names())
            return True
        except Exception as e:
            logger.error("Search ping failed: %s", e)
            return False

    def create_index(self, force_recreate: bool = False) -> bool:
        """
        Create the Azure AI Search index with vector + semantic configuration.
        """
        try:
            existing = list(self.index_client.list_index_names())
            if self.index_name in existing:
                if not force_recreate:
                    logger.info("Index %s already exists", self.index_name)
                    return True
                logger.info("Deleting existing index %s", self.index_name)
                self.index_client.delete_index(self.index_name)

            fields = [
                SimpleField(
                    name="chunk_id",
                    type=SearchFieldDataType.String,
                    key=True,
                    filterable=True,
                ),
                SimpleField(
                    name="doc_id",
                    type=SearchFieldDataType.String,
                    filterable=True,
                    facetable=True,
                ),
                SimpleField(
                    name="section",
                    type=SearchFieldDataType.String,
                    filterable=True,
                ),
                SimpleField(
                    name="parent_section",
                    type=SearchFieldDataType.String,
                    filterable=True,
                ),
                SimpleField(
                    name="level",
                    type=SearchFieldDataType.Int32,
                    filterable=True,
                    sortable=True,
                ),
                SimpleField(
                    name="page",
                    type=SearchFieldDataType.Int32,
                    filterable=True,
                    sortable=True,
                ),
                SearchableField(name="heading", analyzer_name="en.microsoft"),
                SearchableField(name="text", analyzer_name="en.microsoft"),
                SearchableField(name="full_heading"),
                SearchField(
                    name="embedding",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=settings.azure_search_vector_dimensions,
                    vector_search_profile_name="hnsw-profile",
                ),
            ]

            hnsw_params = HnswParameters(
                m=4,
                ef_construction=400,
                ef_search=500,
                metric="cosine",
            )
            vector_search = VectorSearch(
                algorithms=[
                    HnswAlgorithmConfiguration(
                        name="hnsw-algo",
                        parameters=hnsw_params,
                    )
                ],
                profiles=[
                    VectorSearchProfile(
                        name="hnsw-profile",
                        algorithm_configuration_name="hnsw-algo",
                    )
                ],
            )

            semantic_config = SemanticConfiguration(
                name="semantic-config",
                prioritized_fields=SemanticPrioritizedFields(
                    title_field=SemanticField(field_name="heading"),
                    content_fields=[SemanticField(field_name="text")],
                    keywords_fields=[
                        SemanticField(field_name="doc_id"),
                        SemanticField(field_name="section"),
                    ],
                ),
            )

            index = SearchIndex(
                name=self.index_name,
                fields=fields,
                vector_search=vector_search,
                semantic_search=SemanticSearch(configurations=[semantic_config]),
            )

            self.index_client.create_index(index)
            logger.info("Index created: %s", self.index_name)
            return True

        except Exception as e:
            logger.error("create_index failed: %s", e)
            return False

    def upload_chunks(
        self, chunks: list[dict], embeddings: list[list[float]]
    ) -> dict:
        """Upload chunks with embeddings in batches of 100."""
        expected_dim = settings.azure_search_vector_dimensions
        if embeddings:
            actual_dim = len(embeddings[0])
            if actual_dim != expected_dim:
                msg = (
                    f"Embedding length is {actual_dim} but the search index is configured for "
                    f"{expected_dim} (AZURE_SEARCH_VECTOR_DIMENSIONS). Fix: set "
                    f"AZURE_SEARCH_VECTOR_DIMENSIONS={actual_dim} in .env, then call reindex with "
                    f'"force_recreate": true so the index is rebuilt.'
                )
                logger.error(msg)
                return {
                    "uploaded": 0,
                    "failed": len(chunks),
                    "sample_errors": [
                        {
                            "key": None,
                            "error_message": msg,
                        }
                    ],
                }

        documents: list[dict] = []
        for i, chunk in enumerate(chunks):
            documents.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "section": str(chunk.get("section") or ""),
                    "parent_section": str(chunk.get("parent_section") or ""),
                    "level": _coerce_int(chunk.get("level"), 0),
                    "page": _coerce_int(chunk.get("page"), 1),
                    "heading": chunk["heading"],
                    "text": chunk["text"],
                    "full_heading": chunk.get("full_heading") or chunk["heading"],
                    "embedding": embeddings[i],
                }
            )

        uploaded = 0
        failed = 0
        sample_errors: list[dict] = []
        batch_size = 100

        for i in range(0, len(documents), batch_size):
            batch = documents[i : i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(documents) + batch_size - 1) // batch_size
            logger.info(
                "Uploading batch %s/%s to AI Search", batch_num, total_batches
            )
            try:
                results = self.search_client.upload_documents(documents=batch)
                for r in results:
                    if r.succeeded:
                        uploaded += 1
                    else:
                        failed += 1
                        err = (r.error_message or "").strip() or "unknown error"
                        if len(sample_errors) < 5:
                            sample_errors.append(
                                {"key": r.key, "error_message": err}
                            )
                        logger.warning(
                            "Index failed for key=%s status=%s: %s",
                            r.key,
                            r.status_code,
                            err,
                        )
            except Exception as e:
                logger.error("Batch %s upload error: %s", batch_num, e)
                failed += len(batch)
                if len(sample_errors) < 5:
                    sample_errors.append(
                        {
                            "key": None,
                            "error_message": str(e),
                        }
                    )

        logger.info("Upload complete: %s succeeded, %s failed", uploaded, failed)
        out: dict = {"uploaded": uploaded, "failed": failed}
        if sample_errors:
            out["sample_errors"] = sample_errors
        return out

    def vector_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_doc_id: str | None = None,
    ) -> list[dict]:
        """Pure vector search on the embedding field."""
        from azure.search.documents.models import VectorizedQuery

        vector_query = VectorizedQuery(
            vector=query_embedding,
            k_nearest_neighbors=top_k,
            fields="embedding",
        )

        search_kwargs: dict = dict(
            search_text=None,
            vector_queries=[vector_query],
            select=[
                "chunk_id",
                "doc_id",
                "section",
                "parent_section",
                "level",
                "page",
                "heading",
                "text",
                "full_heading",
            ],
            top=top_k,
        )
        if filter_doc_id:
            escaped = filter_doc_id.replace("'", "''")
            search_kwargs["filter"] = f"doc_id eq '{escaped}'"

        results = self.search_client.search(**search_kwargs)

        hits: list[dict] = []
        for r in results:
            hit = dict(r)
            hit["score"] = hit.pop("@search.score", 0.0)
            hits.append(hit)

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits

    def hybrid_keyword_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """Hybrid BM25 + vector search."""
        from azure.search.documents.models import VectorizedQuery

        vector_query = VectorizedQuery(
            vector=query_embedding,
            k_nearest_neighbors=top_k,
            fields="embedding",
        )

        results = self.search_client.search(
            search_text=query_text,
            vector_queries=[vector_query],
            select=[
                "chunk_id",
                "doc_id",
                "section",
                "parent_section",
                "level",
                "page",
                "heading",
                "text",
                "full_heading",
            ],
            top=top_k,
        )

        hits: list[dict] = []
        for r in results:
            hit = dict(r)
            hit["score"] = hit.pop("@search.score", 0.0)
            hits.append(hit)

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits
