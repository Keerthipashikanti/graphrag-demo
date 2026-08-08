import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from app.services.blob_service import BlobService
from app.services.chunking_service import build_chunks, build_section_hierarchy
from app.config import settings
from app.services.cosmos_service import CosmosService
from app.services.doc_intel_service import DocIntelService
from app.services.graph_service import GraphService
from app.services.openai_service import OpenAIService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/ingest", tags=["ingest"])

doc_intel = DocIntelService()
search_service = SearchService()
openai_service = OpenAIService()
graph_service = GraphService()
cosmos_service = CosmosService()

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
CHUNKS_DIR = BACKEND_ROOT / "chunks"

ALLOWED_EXT = {".pdf", ".docx", ".txt"}


def docs_dir() -> Path:
    if settings.local_docs_dir.strip():
        return Path(settings.local_docs_dir.strip()).expanduser().resolve()
    # Default: <workspace>/docs (sibling of graphrag-explorer/), e.g. GraphRAG/docs
    repo_root_docs = (BACKEND_ROOT.parent.parent / "docs").resolve()
    if repo_root_docs.is_dir():
        return repo_root_docs
    return (BACKEND_ROOT.parent / "docs").resolve()


def _doc_id_from_path(root: Path, path: Path) -> str:
    rel = path.relative_to(root)
    stem = str(rel.with_suffix("")).replace("\\", "/")
    return stem.replace("/", "_").replace(" ", "_")

pipeline_status: dict[str, Any] = {
    "state": "idle",
    "progress": [],
    "result": None,
    "error": None,
}


class IngestRequest(BaseModel):
    container_name: Optional[str] = None
    force_reprocess: bool = False
    source: Literal["local", "blob"] = "local"


def log_progress(message: str) -> None:
    logger.info(message)
    pipeline_status["progress"].append(message)


def _doc_id_from_name(name: str) -> str:
    return os.path.splitext(name)[0].replace(" ", "_").replace("/", "_")


def _list_local_files() -> list[Path]:
    root = docs_dir()
    if not root.is_dir():
        return []
    out: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.name.startswith("."):
            continue
        if p.suffix.lower() not in ALLOWED_EXT:
            continue
        out.append(p)
    return sorted(out, key=lambda x: str(x))


def _embed_and_upload_to_search(
    all_chunks: list[dict], *, force_recreate_index: bool
) -> dict:
    """Create index if needed, embed all chunk texts, upload documents to Azure AI Search."""
    log_progress("Phase 2: Creating AI Search index...")
    if not search_service.create_index(force_recreate=force_recreate_index):
        raise RuntimeError("Failed to create Azure AI Search index")

    log_progress("Phase 2: Embedding all chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = openai_service.embed_batch(texts, batch_size=16, delay=0.5)
    log_progress(f"Generated {len(embeddings)} embeddings")

    log_progress("Phase 2: Uploading chunks to AI Search...")
    upload_result = search_service.upload_chunks(all_chunks, embeddings)
    log_progress(f"AI Search upload: {upload_result}")
    return upload_result


def _load_all_cached_chunks_and_hierarchy() -> tuple[list[dict], list[dict]]:
    """Load chunks and hierarchy from chunks/*.json (skips _*.json index files)."""
    if not CHUNKS_DIR.is_dir():
        return [], []
    all_chunks: list[dict] = []
    all_hierarchy: list[dict] = []
    for fname in sorted(os.listdir(CHUNKS_DIR)):
        if fname.startswith("_") or not fname.endswith(".json"):
            continue
        with open(CHUNKS_DIR / fname, encoding="utf-8") as f:
            data = json.load(f)
        for ch in data.get("chunks") or []:
            c = dict(ch)
            c.pop("embedding", None)
            all_chunks.append(c)
        all_hierarchy.extend(data.get("hierarchy") or [])
    return all_chunks, all_hierarchy


def _phase3_entity_extraction_and_graph(
    all_chunks: list[dict],
    all_hierarchy: list[dict],
    *,
    clear_existing: bool,
    label: str = "Phase 3",
) -> dict[str, Any]:
    """LLM triple extraction, write _triples.json, build Cosmos graph."""
    empty: dict[str, Any] = {
        "vertices_added": 0,
        "edges_added": 0,
        "communities": 0,
        "skipped": 0,
    }
    if not all_chunks:
        log_progress(f"{label}: Skipped — no chunks")
        return empty

    log_progress(f"{label}: Extracting entities from chunks (LLM calls)...")
    all_triples: list[dict] = []
    for i, chunk in enumerate(all_chunks):
        triples = openai_service.extract_entities(chunk)
        all_triples.extend(triples)
        time.sleep(0.3)
        if i % 10 == 0:
            log_progress(
                f"  Entity extraction: {i}/{len(all_chunks)} chunks, "
                f"{len(all_triples)} triples so far"
            )
    log_progress(f"{label}: Extracted {len(all_triples)} total triples")

    triples_path = CHUNKS_DIR / "_triples.json"
    with open(triples_path, "w", encoding="utf-8") as f:
        json.dump(all_triples, f, indent=2)
    log_progress(f"{label}: Triples saved to {triples_path.name}")

    log_progress(f"{label}: Building knowledge graph in Cosmos DB...")
    graph_result = graph_service.build_graph_from_chunks(
        all_chunks=all_chunks,
        all_triples=all_triples,
        all_hierarchy=all_hierarchy,
        clear_existing=clear_existing,
    )
    log_progress(f"{label}: Graph built — {graph_result}")
    return graph_result


def _run_pipeline_sync(
    force_reprocess: bool,
    container_name: Optional[str],
    source: Literal["local", "blob"],
) -> None:
    pipeline_status["state"] = "running"
    pipeline_status["progress"] = []
    pipeline_status["result"] = None
    pipeline_status["error"] = None

    try:
        CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

        if source == "local":
            root = docs_dir()
            log_progress(f"Scanning local folder (recursive): {root}")
            paths = _list_local_files()
            log_progress(
                f"Found {len(paths)} local documents: {[str(p.relative_to(root)) for p in paths]}"
            )
            if not paths:
                pipeline_status["state"] = "complete"
                pipeline_status["result"] = {
                    "message": (
                        f"No documents under {root} — add .pdf, .docx, or .txt "
                        "(any subfolder). Optional: set LOCAL_DOCS_DIR in .env."
                    ),
                    "chunks_total": 0,
                    "source": "local",
                    "search_upload": {"uploaded": 0, "failed": 0},
                }
                return

            all_chunks: list[dict] = []
            all_hierarchy: list[dict] = []
            summary: list[dict] = []

            for path in paths:
                doc_id = _doc_id_from_path(root, path)
                chunk_file = CHUNKS_DIR / f"{doc_id}.json"

                if chunk_file.exists() and not force_reprocess:
                    log_progress(f"[{doc_id}] Already processed — loading from cache")
                    with open(chunk_file, encoding="utf-8") as f:
                        saved = json.load(f)
                    for ch in saved["chunks"]:
                        c = dict(ch)
                        c.pop("embedding", None)
                        all_chunks.append(c)
                    all_hierarchy.extend(saved.get("hierarchy", []))
                    summary.append(
                        {
                            "doc_id": doc_id,
                            "chunks": len(saved["chunks"]),
                            "cached": True,
                        }
                    )
                    continue

                log_progress(f"[{doc_id}] Reading {path.name}...")
                file_bytes = path.read_bytes()

                log_progress(f"[{doc_id}] Document Intelligence (layout)...")
                try:
                    raw_elements = doc_intel.analyze_document(
                        file_bytes, doc_id, source_filename=path.name
                    )
                    log_progress(
                        f"[{doc_id}] Layout: {len(raw_elements)} elements"
                    )
                except Exception as e:
                    log_progress(f"[{doc_id}] Document Intelligence FAILED: {e}")
                    summary.append({"doc_id": doc_id, "error": str(e)})
                    continue

                log_progress(f"[{doc_id}] Chunking...")
                chunks = build_chunks(raw_elements, doc_id)
                hierarchy = build_section_hierarchy(chunks)

                with open(chunk_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "doc_id": doc_id,
                            "source": "local",
                            "source_path": str(path.relative_to(root)),
                            "embed_deployment": settings.azure_openai_embed_deployment,
                            "embedding_dimensions": 0,
                            "chunks": chunks,
                            "hierarchy": hierarchy,
                        },
                        f,
                        indent=2,
                    )
                log_progress(f"[{doc_id}] Saved {chunk_file.name}")

                all_chunks.extend(chunks)
                all_hierarchy.extend(hierarchy)
                summary.append(
                    {
                        "doc_id": doc_id,
                        "chunks": len(chunks),
                        "hierarchy": len(hierarchy),
                        "cached": False,
                    }
                )

        else:
            blob_service = BlobService(container_name=container_name)
            log_progress("Listing documents in blob container...")
            documents = blob_service.list_documents()
            log_progress(
                f"Found {len(documents)} documents: {[d['name'] for d in documents]}"
            )

            if not documents:
                pipeline_status["state"] = "complete"
                pipeline_status["result"] = {
                    "message": "No documents found",
                    "chunks_total": 0,
                    "source": "blob",
                    "search_upload": {"uploaded": 0, "failed": 0},
                }
                return

            all_chunks = []
            all_hierarchy = []
            summary = []

            for doc in documents:
                blob_name = doc["name"]
                doc_id = _doc_id_from_name(blob_name)
                chunk_file = CHUNKS_DIR / f"{doc_id}.json"

                if chunk_file.exists() and not force_reprocess:
                    log_progress(f"[{doc_id}] Already processed — loading from cache")
                    with open(chunk_file, encoding="utf-8") as f:
                        saved = json.load(f)
                    for ch in saved["chunks"]:
                        c = dict(ch)
                        c.pop("embedding", None)
                        all_chunks.append(c)
                    all_hierarchy.extend(saved.get("hierarchy", []))
                    summary.append(
                        {
                            "doc_id": doc_id,
                            "chunks": len(saved["chunks"]),
                            "cached": True,
                        }
                    )
                    continue

                log_progress(f"[{doc_id}] Downloading blob...")
                try:
                    file_bytes = blob_service.download_document(blob_name)
                except Exception as e:
                    log_progress(f"[{doc_id}] Blob download FAILED: {e}")
                    summary.append({"doc_id": doc_id, "error": str(e)})
                    continue

                log_progress(f"[{doc_id}] Document Intelligence (layout)...")
                try:
                    raw_elements = doc_intel.analyze_document(
                        file_bytes, doc_id, source_filename=blob_name
                    )
                    log_progress(
                        f"[{doc_id}] Layout: {len(raw_elements)} elements"
                    )
                except Exception as e:
                    log_progress(f"[{doc_id}] Document Intelligence FAILED: {e}")
                    summary.append({"doc_id": doc_id, "error": str(e)})
                    continue

                log_progress(f"[{doc_id}] Chunking...")
                chunks = build_chunks(raw_elements, doc_id)
                hierarchy = build_section_hierarchy(chunks)

                with open(chunk_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "doc_id": doc_id,
                            "source": "blob",
                            "blob_name": blob_name,
                            "embed_deployment": settings.azure_openai_embed_deployment,
                            "embedding_dimensions": 0,
                            "chunks": chunks,
                            "hierarchy": hierarchy,
                        },
                        f,
                        indent=2,
                    )
                log_progress(f"[{doc_id}] Saved {chunk_file.name}")

                all_chunks.extend(chunks)
                all_hierarchy.extend(hierarchy)
                summary.append(
                    {
                        "doc_id": doc_id,
                        "chunks": len(chunks),
                        "hierarchy": len(hierarchy),
                        "cached": False,
                    }
                )

        upload_result = {"uploaded": 0, "failed": 0}
        if all_chunks:
            upload_result = _embed_and_upload_to_search(
                all_chunks, force_recreate_index=False
            )
        else:
            log_progress("Phase 2: Skipped — no chunks to index")

        graph_result = _phase3_entity_extraction_and_graph(
            all_chunks,
            all_hierarchy,
            clear_existing=False,
            label="Phase 3",
        )

        index_file = CHUNKS_DIR / "_index.json"
        with open(index_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_chunks": len(all_chunks),
                    "total_hierarchy": len(all_hierarchy),
                    "documents": summary,
                    "source": source,
                    "search_upload": upload_result,
                    "graph": graph_result,
                },
                f,
                indent=2,
            )

        result = {
            "total_chunks": len(all_chunks),
            "total_hierarchy": len(all_hierarchy),
            "documents": summary,
            "source": source,
            "search_upload": upload_result,
            "graph": graph_result,
        }
        log_progress(f"Pipeline complete. Total chunks: {len(all_chunks)}")
        pipeline_status["state"] = "complete"
        pipeline_status["result"] = result

    except Exception as e:
        logger.error("Pipeline error: %s", e, exc_info=True)
        pipeline_status["state"] = "error"
        pipeline_status["error"] = str(e)


async def run_pipeline(
    force_reprocess: bool,
    container_name: Optional[str],
    source: Literal["local", "blob"],
) -> None:
    await asyncio.to_thread(
        _run_pipeline_sync, force_reprocess, container_name, source
    )


class ReindexRequest(BaseModel):
    force_recreate: bool = False


def _run_reindex_sync(force_recreate: bool) -> None:
    pipeline_status["state"] = "running"
    pipeline_status["progress"] = []
    pipeline_status["result"] = None
    pipeline_status["error"] = None

    try:
        if not CHUNKS_DIR.is_dir():
            raise RuntimeError("Chunks directory does not exist")

        all_chunks: list[dict] = []
        for fname in sorted(os.listdir(CHUNKS_DIR)):
            if fname.startswith("_") or not fname.endswith(".json"):
                continue
            with open(CHUNKS_DIR / fname, encoding="utf-8") as f:
                data = json.load(f)
            for ch in data.get("chunks") or []:
                c = dict(ch)
                c.pop("embedding", None)
                all_chunks.append(c)

        if not all_chunks:
            log_progress("Reindex: no chunks found under chunks/*.json")
            pipeline_status["state"] = "complete"
            pipeline_status["result"] = {
                "message": "No cached chunks found to reindex",
                "search_upload": {"uploaded": 0, "failed": 0},
            }
            return

        upload_result = _embed_and_upload_to_search(
            all_chunks, force_recreate_index=force_recreate
        )
        pipeline_status["state"] = "complete"
        pipeline_status["result"] = {
            "total_chunks": len(all_chunks),
            "reindex": True,
            "search_upload": upload_result,
        }
        log_progress(f"Reindex complete. search_upload={upload_result}")
    except Exception as e:
        logger.error("Reindex error: %s", e, exc_info=True)
        pipeline_status["state"] = "error"
        pipeline_status["error"] = str(e)


async def run_reindex(force_recreate: bool) -> None:
    await asyncio.to_thread(_run_reindex_sync, force_recreate)


class GraphRagFromChunksRequest(BaseModel):
    """Entity extraction + Cosmos graph only (does not touch AI Search)."""

    clear_existing: bool = True


def _run_graph_rag_from_chunks_sync(clear_existing: bool) -> None:
    """Load cached chunk JSON → extract triples → build graph. Skips Phase 2."""
    pipeline_status["state"] = "running"
    pipeline_status["progress"] = []
    pipeline_status["result"] = None
    pipeline_status["error"] = None

    try:
        all_chunks, all_hierarchy = _load_all_cached_chunks_and_hierarchy()
        if not all_chunks:
            raise RuntimeError(
                "No chunks found under chunks/*.json — add or ingest documents first"
            )

        graph_result = _phase3_entity_extraction_and_graph(
            all_chunks,
            all_hierarchy,
            clear_existing=clear_existing,
            label="Graph RAG",
        )

        index_file = CHUNKS_DIR / "_index.json"
        if index_file.is_file():
            try:
                with open(index_file, encoding="utf-8") as f:
                    idx = json.load(f)
                idx["graph"] = graph_result
                idx["total_chunks"] = len(all_chunks)
                idx["total_hierarchy"] = len(all_hierarchy)
                with open(index_file, "w", encoding="utf-8") as f:
                    json.dump(idx, f, indent=2)
            except Exception as exc:
                logger.warning("Could not update _index.json: %s", exc)

        pipeline_status["state"] = "complete"
        pipeline_status["result"] = {
            "graph_rag_only": True,
            "total_chunks": len(all_chunks),
            "total_hierarchy": len(all_hierarchy),
            "graph": graph_result,
        }
        log_progress("Graph RAG from chunks complete.")
    except Exception as e:
        logger.error("Graph RAG from chunks error: %s", e, exc_info=True)
        pipeline_status["state"] = "error"
        pipeline_status["error"] = str(e)


async def run_graph_rag_from_chunks(clear_existing: bool) -> None:
    await asyncio.to_thread(_run_graph_rag_from_chunks_sync, clear_existing)


class RebuildGraphRequest(BaseModel):
    clear_existing: bool = True


def _run_rebuild_graph_sync(clear_existing: bool) -> None:
    pipeline_status["state"] = "running"
    pipeline_status["progress"] = []
    pipeline_status["result"] = None
    pipeline_status["error"] = None

    try:
        if not CHUNKS_DIR.is_dir():
            raise RuntimeError("Chunks directory does not exist")

        all_chunks, all_hierarchy = _load_all_cached_chunks_and_hierarchy()

        triples_path = CHUNKS_DIR / "_triples.json"
        if not triples_path.is_file():
            raise FileNotFoundError(
                "chunks/_triples.json not found — run full ingest first to extract triples"
            )
        with open(triples_path, encoding="utf-8") as f:
            all_triples = json.load(f)

        log_progress(
            "Rebuild graph: constructing Cosmos graph from cached triples..."
        )
        graph_result = graph_service.build_graph_from_chunks(
            all_chunks=all_chunks,
            all_triples=all_triples,
            all_hierarchy=all_hierarchy,
            clear_existing=clear_existing,
        )
        log_progress(f"Graph rebuild complete — {graph_result}")
        pipeline_status["state"] = "complete"
        pipeline_status["result"] = {
            "rebuild_graph": True,
            "total_chunks": len(all_chunks),
            "graph": graph_result,
        }
    except Exception as e:
        logger.error("Rebuild graph error: %s", e, exc_info=True)
        pipeline_status["state"] = "error"
        pipeline_status["error"] = str(e)


async def run_rebuild_graph(clear_existing: bool) -> None:
    await asyncio.to_thread(_run_rebuild_graph_sync, clear_existing)


@router.post("/")
async def trigger_ingest(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if pipeline_status["state"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Pipeline is already running. Poll /api/ingest/status for progress.",
        )

    background_tasks.add_task(
        run_pipeline,
        request.force_reprocess,
        request.container_name,
        request.source,
    )
    return {
        "message": "Ingestion pipeline started",
        "status": "running",
        "source": request.source,
        "poll": "/api/ingest/status",
    }


@router.post("/reindex")
async def trigger_reindex(
    request: ReindexRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if pipeline_status["state"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Pipeline is already running. Poll /api/ingest/status for progress.",
        )
    background_tasks.add_task(run_reindex, request.force_recreate)
    return {
        "message": "Reindex started (cached chunks → AI Search)",
        "status": "running",
        "force_recreate": request.force_recreate,
        "poll": "/api/ingest/status",
    }


@router.post("/graph-rag")
async def trigger_graph_rag_from_chunks(
    request: GraphRagFromChunksRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Graph RAG only: read chunks/*.json, run LLM entity extraction, write
    _triples.json, build Cosmos graph. Does not call AI Search or embeddings.
    """
    if pipeline_status["state"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Pipeline is already running. Poll /api/ingest/status for progress.",
        )
    background_tasks.add_task(run_graph_rag_from_chunks, request.clear_existing)
    return {
        "message": "Graph RAG started (chunks → triples → Cosmos)",
        "status": "running",
        "clear_existing": request.clear_existing,
        "poll": "/api/ingest/status",
    }


@router.post("/rebuild-graph")
async def trigger_rebuild_graph(
    request: RebuildGraphRequest,
    background_tasks: BackgroundTasks,
) -> dict:
    if pipeline_status["state"] == "running":
        raise HTTPException(
            status_code=409,
            detail="Pipeline is already running. Poll /api/ingest/status for progress.",
        )
    background_tasks.add_task(run_rebuild_graph, request.clear_existing)
    return {
        "message": "Graph rebuild started (Cosmos from _triples.json)",
        "status": "running",
        "clear_existing": request.clear_existing,
        "poll": "/api/ingest/status",
    }


@router.get("/graph-stats")
async def graph_stats() -> dict:
    return await asyncio.to_thread(cosmos_service.get_graph_stats)


@router.get("/local-docs")
async def local_docs_status() -> dict:
    """Files waiting in graphrag-explorer/docs (before ingest)."""
    root = docs_dir()
    paths = _list_local_files()
    return {
        "directory": str(root),
        "count": len(paths),
        "files": [
            {"path": str(p.relative_to(root)), "size": p.stat().st_size}
            for p in paths
        ],
    }


@router.get("/status")
async def get_status() -> dict:
    return pipeline_status


@router.get("/chunks")
async def list_chunks() -> dict:
    index_file = CHUNKS_DIR / "_index.json"
    if index_file.exists():
        with open(index_file, encoding="utf-8") as f:
            return json.load(f)

    if not CHUNKS_DIR.exists():
        return {"total_chunks": 0, "documents": []}

    docs: list[dict] = []
    for fname in os.listdir(CHUNKS_DIR):
        if fname.startswith("_") or not fname.endswith(".json"):
            continue
        with open(CHUNKS_DIR / fname, encoding="utf-8") as f:
            data = json.load(f)
            docs.append(
                {
                    "doc_id": data.get("doc_id"),
                    "chunks": len(data.get("chunks", [])),
                }
            )
    return {"documents": docs}


@router.get("/chunks/{doc_id}")
async def get_doc_chunks(doc_id: str, omit_embeddings: bool = False) -> dict:
    chunk_file = CHUNKS_DIR / f"{doc_id}.json"
    if not chunk_file.exists():
        raise HTTPException(
            status_code=404, detail=f"No chunks found for {doc_id}"
        )
    with open(chunk_file, encoding="utf-8") as f:
        data = json.load(f)
    if omit_embeddings:
        for ch in data.get("chunks") or []:
            ch.pop("embedding", None)
    return data
