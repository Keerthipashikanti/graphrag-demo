from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    azure_storage_connection_string: str = ""
    azure_storage_container_name: str = "documents"

    azure_document_intelligence_endpoint: str = ""
    azure_document_intelligence_key: str = ""

    azure_openai_endpoint: str = ""
    azure_openai_key: str = ""
    azure_openai_chat_deployment: str = "gpt-4o"
    azure_openai_embed_deployment: str = "text-embedding-3-large"
    azure_openai_api_version: str = "2024-02-15-preview"

    azure_search_endpoint: str = ""
    azure_search_key: str = ""
    azure_search_index_name: str = "graphrag-chunks"
    # Must match the vector size your embed deployment returns (e.g. 3072 for text-embedding-3-large, 1536 for ada-002).
    azure_search_vector_dimensions: int = 3072

    azure_cosmos_gremlin_endpoint: str = ""
    azure_cosmos_key: str = ""
    azure_cosmos_database: str = "graphrag"
    azure_cosmos_graph: str = "knowledge-graph"
    # Property name used as partition key in the Cosmos Gremlin graph container
    # (e.g. "name" when partition key path is /name).
    azure_cosmos_partition_key_property: str = "name"

    port: int = 8000
    frontend_url: str = "http://localhost:5173"

    # Local ingest: default <workspace>/docs; set LOCAL_DOCS_DIR to override (absolute path)
    local_docs_dir: str = ""

    def validate_azure_config(self) -> None:
        required_fields = [
            "azure_storage_connection_string",
            "azure_document_intelligence_endpoint",
            "azure_document_intelligence_key",
            "azure_openai_endpoint",
            "azure_openai_key",
            "azure_search_endpoint",
            "azure_search_key",
            "azure_cosmos_gremlin_endpoint",
            "azure_cosmos_key",
        ]
        missing = [field for field in required_fields if not getattr(self, field, "").strip()]
        if missing:
            raise ValueError(
                "Missing required Azure configuration fields: " + ", ".join(missing)
            )


settings = Settings()
