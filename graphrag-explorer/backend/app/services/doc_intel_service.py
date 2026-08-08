import logging
from io import BytesIO
from typing import Any, Callable

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import HttpResponseError

from app.config import settings

logger = logging.getLogger(__name__)


def _content_type_for_filename(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".docx"):
        return (
            "application/vnd.openxmlformats-officedocument."
            "wordprocessingml.document"
        )
    if lower.endswith(".txt"):
        return "text/plain"
    return "application/octet-stream"


def _parse_analyze_result(result, doc_id: str) -> list[dict]:
    raw_elements: list[dict] = []
    order = 0

    if result.paragraphs:
        for para in result.paragraphs:
            page_num = 1
            if para.bounding_regions:
                page_num = para.bounding_regions[0].page_number

            raw_role = para.role
            if raw_role is not None and hasattr(raw_role, "value"):
                role = raw_role.value
            else:
                role = raw_role
            if role in ("title", "sectionHeading"):
                pass
            else:
                role = "body"

            content = para.content.strip() if para.content else ""
            if not content:
                continue

            raw_elements.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "role": role,
                    "content": content,
                    "order": order,
                }
            )
            order += 1

    if result.tables:
        for table in result.tables:
            page_num = 1
            if table.bounding_regions:
                page_num = table.bounding_regions[0].page_number

            rows: dict[int, dict[int, str]] = {}
            for cell in table.cells:
                r = cell.row_index
                c = cell.column_index
                if r not in rows:
                    rows[r] = {}
                text = (cell.content or "").strip()
                rows[r][c] = text

            lines: list[str] = []
            for r in sorted(rows.keys()):
                row_cells = [rows[r].get(c, "") for c in range(table.column_count)]
                lines.append(" | ".join(row_cells))

            table_text = "Table:\n" + "\n".join(lines)

            raw_elements.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "role": "table",
                    "content": table_text,
                    "order": order,
                }
            )
            order += 1

    raw_elements.sort(key=lambda x: x["order"])
    return raw_elements


def _extract_docx_local(file_bytes: bytes, doc_id: str) -> list[dict]:
    """When Document Intelligence rejects OOXML, extract paragraphs locally."""
    import docx

    doc = docx.Document(BytesIO(file_bytes))
    raw_elements: list[dict] = []
    order = 0
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "title" in style_name and "subtitle" not in style_name:
            role = "title"
        elif "heading" in style_name:
            role = "sectionHeading"
        else:
            role = "body"
        raw_elements.append(
            {
                "doc_id": doc_id,
                "page": 1,
                "role": role,
                "content": text,
                "order": order,
            }
        )
        order += 1
    logger.warning(
        "Document Intelligence unavailable for %s; used python-docx (%s paragraphs)",
        doc_id,
        len(raw_elements),
    )
    return raw_elements


def _extract_pdf_local(file_bytes: bytes, doc_id: str) -> list[dict]:
    """When Document Intelligence fails, extract text per page with pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(BytesIO(file_bytes))
    raw_elements: list[dict] = []
    order = 0
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for block in text.split("\n\n"):
            block = " ".join(block.split()).strip()
            if not block:
                continue
            raw_elements.append(
                {
                    "doc_id": doc_id,
                    "page": page_num,
                    "role": "body",
                    "content": block,
                    "order": order,
                }
            )
            order += 1
    logger.warning(
        "Document Intelligence unavailable for %s; used pypdf (%s elements)",
        doc_id,
        len(raw_elements),
    )
    return raw_elements


def _extract_txt_local(file_bytes: bytes, doc_id: str) -> list[dict]:
    text = file_bytes.decode("utf-8", errors="replace")
    raw_elements: list[dict] = []
    order = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        raw_elements.append(
            {
                "doc_id": doc_id,
                "page": 1,
                "role": "body",
                "content": line,
                "order": order,
            }
        )
        order += 1
    return raw_elements


class DocIntelService:
    def __init__(self) -> None:
        self.client = DocumentIntelligenceClient(
            endpoint=settings.azure_document_intelligence_endpoint,
            credential=AzureKeyCredential(settings.azure_document_intelligence_key),
        )

    def ping(self) -> bool:
        return True

    def analyze_document(
        self, file_bytes: bytes, doc_id: str, source_filename: str = ""
    ) -> list[dict]:
        fname = source_filename or doc_id
        if not file_bytes:
            raise ValueError("Empty file bytes")

        logger.info(
            "Analyzing document: %s (%s bytes)",
            doc_id,
            len(file_bytes),
        )

        attempts: list[tuple[str, Callable[[], Any]]] = []

        def binary_octet() -> Any:
            buf = BytesIO(file_bytes)
            buf.seek(0)
            return self.client.begin_analyze_document(
                model_id="prebuilt-layout",
                analyze_request=buf,
                content_type="application/octet-stream",
            )

        def binary_typed() -> Any:
            buf = BytesIO(file_bytes)
            buf.seek(0)
            return self.client.begin_analyze_document(
                model_id="prebuilt-layout",
                analyze_request=buf,
                content_type=_content_type_for_filename(fname),
            )

        def json_base64() -> Any:
            return self.client.begin_analyze_document(
                model_id="prebuilt-layout",
                analyze_request=AnalyzeDocumentRequest(bytes_source=file_bytes),
            )

        attempts.append(("binary+application/octet-stream", binary_octet))
        attempts.append(("binary+typed-mime", binary_typed))
        attempts.append(("json+base64Source", json_base64))

        last_err: Exception | None = None
        for name, start in attempts:
            try:
                poller = start()
                result = poller.result()
                raw = _parse_analyze_result(result, doc_id)
                logger.info(
                    "Document Intelligence OK (%s): %s elements for %s",
                    name,
                    len(raw),
                    doc_id,
                )
                return raw
            except HttpResponseError as e:
                last_err = e
                logger.warning("Document Intelligence %s failed: %s", name, e)
            except Exception as e:
                last_err = e
                logger.warning("Document Intelligence %s failed: %s", name, e)

        logger.warning(
            "All Document Intelligence strategies failed for %s; trying local extract",
            doc_id,
        )
        lower = fname.lower()
        if lower.endswith(".docx"):
            return _extract_docx_local(file_bytes, doc_id)
        if lower.endswith(".pdf"):
            return _extract_pdf_local(file_bytes, doc_id)
        if lower.endswith(".txt"):
            return _extract_txt_local(file_bytes, doc_id)

        if last_err:
            raise last_err
        raise RuntimeError("Document analysis failed")
