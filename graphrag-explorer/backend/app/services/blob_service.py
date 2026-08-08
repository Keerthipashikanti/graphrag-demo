import logging
from typing import Optional
from urllib.parse import quote

from azure.storage.blob import BlobServiceClient

from app.config import settings

logger = logging.getLogger(__name__)


class BlobService:
    def __init__(self, container_name: Optional[str] = None) -> None:
        self.client = BlobServiceClient.from_connection_string(
            settings.azure_storage_connection_string
        )
        self.container_name = container_name or settings.azure_storage_container_name

    def ping(self) -> bool:
        try:
            # azure-storage-blob uses results_per_page, not max_results
            _ = next(iter(self.client.list_containers(results_per_page=1)), None)
            return True
        except Exception as e:
            logger.error("Blob ping failed: %s", e)
            return False

    def list_documents(self) -> list[dict]:
        """
        List all blobs in the container.
        Returns list of dicts: { name, size, last_modified, content_type }
        Only return blobs where name ends with .pdf, .docx, or .txt
        """
        container_client = self.client.get_container_client(self.container_name)
        blobs: list[dict] = []
        for blob in container_client.list_blobs():
            ext = blob.name.lower().rsplit(".", 1)[-1] if "." in blob.name else ""
            if ext not in ("pdf", "docx", "txt"):
                continue
            content_type = None
            if blob.content_settings is not None:
                content_type = getattr(blob.content_settings, "content_type", None)
            blobs.append(
                {
                    "name": blob.name,
                    "size": blob.size,
                    "last_modified": blob.last_modified.isoformat()
                    if blob.last_modified
                    else None,
                    "content_type": content_type,
                }
            )
        logger.info("Found %s documents in blob container", len(blobs))
        return blobs

    def get_blob_url(self, blob_name: str) -> str:
        """
        Return the full URL to a blob for Document Intelligence (url_source).
        Format: https://{account}.blob.core.windows.net/{container}/{blob_name}
        For private containers, add a SAS token in the portal or extend this method.
        """
        parts = {}
        for part in settings.azure_storage_connection_string.split(";"):
            if "=" in part:
                k, v = part.split("=", 1)
                parts[k.strip()] = v.strip()
        account_name = parts.get("AccountName", "")
        path = "/".join(quote(seg, safe="") for seg in blob_name.split("/"))
        container = quote(self.container_name, safe="")
        return (
            f"https://{account_name}.blob.core.windows.net/{container}/{path}"
        )

    def download_document(self, blob_name: str) -> bytes:
        """Download blob content as bytes."""
        container_client = self.client.get_container_client(self.container_name)
        blob_client = container_client.get_blob_client(blob_name)
        return blob_client.download_blob().readall()
