import asyncio
from datetime import datetime, timezone
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.ingest import router as ingest_router
from app.routes.query import router as query_router
from app.services.blob_service import BlobService
from app.services.cosmos_service import CosmosService
from app.services.doc_intel_service import DocIntelService
from app.services.openai_service import OpenAIService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)


def _service_ping(service_cls: type) -> bool:
    """Run SDK sync I/O off the FastAPI/uvloop thread (gremlinpython/aiohttp + nested loops)."""
    return bool(service_cls().ping())


app = FastAPI(title="GraphRAG Explorer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.frontend_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router)
app.include_router(query_router)


@app.on_event("startup")
async def on_startup() -> None:
    logger.info("GraphRAG Explorer API started")
    try:
        settings.validate_azure_config()
    except ValueError as exc:
        logger.warning("Azure config incomplete: %s", exc)


@app.get("/api/health")
async def health_check() -> dict:
    status = "ok"
    services = {
        "blob": False,
        "doc_intelligence": False,
        "search": False,
        "cosmos": False,
        "openai": False,
    }

    checks = [
        ("blob", BlobService),
        ("doc_intelligence", DocIntelService),
        ("search", SearchService),
        ("cosmos", CosmosService),
        ("openai", OpenAIService),
    ]

    for name, service_cls in checks:
        try:
            services[name] = await asyncio.to_thread(_service_ping, service_cls)
        except Exception as exc:
            services[name] = False
            status = "degraded"
            logger.warning("Health ping failed for %s: %s", name, exc)

    if not all(services.values()):
        status = "degraded"

    return {
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "services": services,
    }
