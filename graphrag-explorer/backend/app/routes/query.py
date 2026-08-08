import asyncio
import json
import logging
import os
import time
from pathlib import Path

from azure.core.exceptions import HttpResponseError, ResourceNotFoundError
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.graph_service import GraphService
from app.services.openai_service import OpenAIService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/query", tags=["query"])

openai_service = OpenAIService()
search_service = SearchService()
graph_service = GraphService()

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
CHUNKS_DIR = BACKEND_ROOT / "chunks"


def load_chunks_by_id() -> dict:
    """Load all cached chunks from chunks/*.json keyed by chunk_id."""
    chunks_by_id: dict = {}
    if not CHUNKS_DIR.is_dir():
        return chunks_by_id
    for fname in os.listdir(CHUNKS_DIR):
        if fname.startswith("_") or not fname.endswith(".json"):
            continue
        try:
            with open(CHUNKS_DIR / fname, encoding="utf-8") as f:
                data = json.load(f)
            for chunk in data.get("chunks") or []:
                cid = chunk.get("chunk_id")
                if cid:
                    chunks_by_id[cid] = chunk
        except Exception:
            pass
    return chunks_by_id


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    filter_doc_id: str | None = None
    use_hybrid: bool = False
    hops: int = Field(default=2, ge=1, le=6, description="Gremlin repeat() depth for graph traversal")


class QueryResponse(BaseModel):
    mode: str
    answer: str
    chunks_used: list[dict]
    debug: dict
    latency_ms: float


class DebugRequest(BaseModel):
    query: str


def _is_index_missing_error(exc: BaseException) -> bool:
    if isinstance(exc, ResourceNotFoundError):
        return True
    if isinstance(exc, HttpResponseError) and exc.status_code == 404:
        return True
    msg = str(exc).lower()
    return "index" in msg and "not found" in msg


@router.post("/vector", response_model=QueryResponse)
async def query_vector(request: QueryRequest) -> QueryResponse:
    """
    Pure AI Search vector retrieval (optional hybrid keyword + vector via use_hybrid).
    """
    start = time.time()
    try:
        query_embedding = openai_service.embed_text(request.query)

        if request.use_hybrid:
            results = search_service.hybrid_keyword_search(
                query_text=request.query,
                query_embedding=query_embedding,
                top_k=request.top_k,
            )
            mode = "hybrid-keyword"
        else:
            results = search_service.vector_search(
                query_embedding=query_embedding,
                top_k=request.top_k,
                filter_doc_id=request.filter_doc_id,
            )
            mode = "vector"

        if not results:
            return QueryResponse(
                mode=mode,
                answer="No relevant chunks found in the search index.",
                chunks_used=[],
                debug={
                    "query_embedding_dim": len(query_embedding),
                    "chunks_retrieved": 0,
                    "top_scores": [],
                    "filter_applied": request.filter_doc_id,
                },
                latency_ms=round((time.time() - start) * 1000, 1),
            )

        context_parts: list[str] = []
        for r in results:
            context_parts.append(
                f"[Document: {r['doc_id']} | Section: {r['section']} | {r['heading']}]\n"
                f"{r['text']}\n---"
            )
        context = "\n\n".join(context_parts)

        answer = openai_service.generate_answer(context, request.query, mode)

        latency = (time.time() - start) * 1000
        return QueryResponse(
            mode=mode,
            answer=answer,
            chunks_used=[
                {
                    "chunk_id": r["chunk_id"],
                    "doc_id": r["doc_id"],
                    "section": r["section"],
                    "heading": r["heading"],
                    "score": round(float(r["score"]), 4),
                }
                for r in results
            ],
            debug={
                "query_embedding_dim": len(query_embedding),
                "chunks_retrieved": len(results),
                "top_scores": [round(float(r["score"]), 4) for r in results[:3]],
                "filter_applied": request.filter_doc_id,
            },
            latency_ms=round(latency, 1),
        )

    except Exception as e:
        if _is_index_missing_error(e):
            raise HTTPException(
                status_code=404,
                detail="Search index not found. Run ingestion first.",
            ) from e
        logger.error("Vector query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/graph", response_model=QueryResponse)
async def query_graph(request: QueryRequest) -> QueryResponse:
    """Graph RAG: seed entities, traverse Cosmos, retrieve chunks, generate answer."""
    start = time.time()
    try:
        chunks_by_id = await asyncio.to_thread(load_chunks_by_id)

        def _run() -> dict:
            return graph_service.graph_query(
                query=request.query,
                chunks_by_id=chunks_by_id,
                top_k=request.top_k,
                hops=request.hops,
            )

        result = await asyncio.to_thread(_run)
        latency = (time.time() - start) * 1000
        return QueryResponse(
            mode=result["mode"],
            answer=result["answer"],
            chunks_used=result["chunks_used"],
            debug={
                **result.get("debug", {}),
                "seed_nodes": result.get("seed_nodes", []),
                "triples_found": result.get("triples_found", 0),
                "communities_matched": result.get("communities_matched", 0),
            },
            latency_ms=round(latency, 1),
        )
    except Exception as e:
        logger.error("Graph query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/hybrid")
async def query_hybrid(request: QueryRequest) -> QueryResponse:
    """
    Hybrid RAG: fuse AI Search hybrid hits with graph traversal context.
    """
    start = time.time()
    try:
        chunks_by_id = await asyncio.to_thread(load_chunks_by_id)
        query_embedding = openai_service.embed_text(request.query)

        ai_hits = search_service.hybrid_keyword_search(
            query_text=request.query,
            query_embedding=query_embedding,
            top_k=max(request.top_k * 2, 6),
        )

        graph_result = await asyncio.to_thread(
            graph_service.graph_query,
            request.query,
            chunks_by_id,
            request.top_k,
            request.hops,
        )

        ai_score_by_chunk: dict[str, float] = {}
        for h in ai_hits:
            cid = str(h.get("chunk_id", ""))
            if cid:
                ai_score_by_chunk[cid] = float(h.get("score", 0.0))

        merged_chunks: list[dict] = []
        seen: set[str] = set()

        for h in ai_hits:
            cid = str(h.get("chunk_id", ""))
            if not cid or cid in seen:
                continue
            seen.add(cid)
            merged_chunks.append(
                {
                    "chunk_id": cid,
                    "doc_id": h.get("doc_id", ""),
                    "section": h.get("section", ""),
                    "heading": h.get("heading", ""),
                    "score": round(float(h.get("score", 0.0)), 4),
                    "text": h.get("text", ""),
                }
            )

        for gc in graph_result.get("chunks_used", []):
            cid = str(gc.get("chunk_id", ""))
            if not cid or cid in seen:
                continue
            seen.add(cid)
            src = chunks_by_id.get(cid) or {}
            merged_chunks.append(
                {
                    "chunk_id": cid,
                    "doc_id": gc.get("doc_id", src.get("doc_id", "")),
                    "section": gc.get("section", src.get("section", "")),
                    "heading": gc.get("heading", src.get("heading", "")),
                    "score": round(ai_score_by_chunk.get(cid, 0.0), 4),
                    "text": src.get("text", ""),
                }
            )

        merged_chunks = merged_chunks[: max(request.top_k, 1)]

        if not merged_chunks:
            return QueryResponse(
                mode="hybrid",
                answer="No relevant context found in AI Search or graph traversal.",
                chunks_used=[],
                debug={
                    "query_embedding_dim": len(query_embedding),
                    "ai_hits": len(ai_hits),
                    "graph_seed_nodes": graph_result.get("seed_nodes", []),
                    "graph_triples_found": graph_result.get("triples_found", 0),
                    "communities_matched": graph_result.get("communities_matched", 0),
                    "graph_hops": request.hops,
                },
                latency_ms=round((time.time() - start) * 1000, 1),
            )

        context_parts: list[str] = []
        context_parts.append("=== AI Search Hybrid Hits ===")
        for ch in merged_chunks:
            context_parts.append(
                f"[Document: {ch['doc_id']} | Section: {ch['section']} | {ch['heading']}]\n"
                f"{ch['text']}\n---"
            )

        graph_answer = graph_result.get("answer", "")
        if graph_answer:
            context_parts.append("\n=== Graph-derived Notes ===")
            context_parts.append(str(graph_answer))

        context = "\n\n".join(context_parts)
        answer = openai_service.generate_answer(context, request.query, "Hybrid RAG")

        latency = (time.time() - start) * 1000
        return QueryResponse(
            mode="hybrid",
            answer=answer,
            chunks_used=[
                {
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "section": c["section"],
                    "heading": c["heading"],
                    "score": c["score"],
                }
                for c in merged_chunks
            ],
            debug={
                "query_embedding_dim": len(query_embedding),
                "ai_hits": len(ai_hits),
                "graph_seed_nodes": graph_result.get("seed_nodes", []),
                "graph_triples_found": graph_result.get("triples_found", 0),
                "communities_matched": graph_result.get("communities_matched", 0),
                "graph_hops": request.hops,
                "merged_chunks": len(merged_chunks),
            },
            latency_ms=round(latency, 1),
        )
    except Exception as e:
        logger.error("Hybrid query failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/debug/entity-linking")
async def debug_entity_linking(request: DebugRequest):
    """
    Debug endpoint: shows exactly how entity linking resolves
    a query to graph seed nodes.
    """
    try:
        return graph_service.debug_entity_linking(request.query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/debug/graph-sample")
async def debug_graph_sample():
    """
    Returns first 50 vertices and a sample of edges from graph.
    """
    try:
        vertices = graph_service.cosmos.get_all_vertices()
        edges_sample = graph_service.cosmos.get_all_edges()
        return {
            "vertex_count": len(vertices),
            "edge_count": len(edges_sample),
            "vertices": vertices[:50],
            "edges_sample": edges_sample[:30],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
