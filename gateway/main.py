"""
FastAPI Gateway for the Distributed Semantic Cache & Stateful Routing System.

Architecture:
    Client -> FastAPI Gateway (:8080)
                ├── ConsistentHash ring (FNV-1a, 150 virtual nodes per node)
                ├── Shared sentence-transformers embedding model (all-MiniLM-L6-v2, 384-dim)
                └── 3-node Redis Stack cluster (redis-1, redis-2, redis-3)
"""
from contextlib import asynccontextmanager
import logging
import os
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from redisvl.utils.vectorize import HFTextVectorizer

from consistent_hash import ConsistentHash
from semantic_cache import SemanticCacheManager

logging.basicConfig(
    level=logging.INFO,
    format='{"time": "%(asctime)s", "level": "%(levelname)s", "msg": "%(message)s"}',
)
logger = logging.getLogger(__name__)

DEFAULT_REDIS_NODES = "redis://localhost:6379,redis://localhost:6380,redis://localhost:6381"
HASH_REPLICAS = int(os.getenv("HASH_REPLICAS", "150"))
DISTANCE_THRESHOLD = float(os.getenv("CACHE_DISTANCE_THRESHOLD", "0.2"))
CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
REDIS_INDEX_NAME = os.getenv("REDIS_INDEX_NAME", "llmcache")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
LLM_PROVIDER = "gemini" if os.getenv("GEMINI_API_KEY", "").strip() else "dummy"


def _parse_redis_nodes() -> List[str]:
    raw = os.getenv("REDIS_NODES", DEFAULT_REDIS_NODES)
    return [node.strip() for node in raw.split(",") if node.strip()]


hash_ring = ConsistentHash(replicas=HASH_REPLICAS)
cache_managers: Dict[str, SemanticCacheManager] = {}
shared_vectorizer: Optional[HFTextVectorizer] = None


def _get_or_init_manager(redis_url: str) -> SemanticCacheManager:
    """Return the SemanticCacheManager for a Redis node, initializing lazily if needed."""
    manager = cache_managers.get(redis_url)
    if manager is not None:
        return manager

    manager = SemanticCacheManager(
        redis_url=redis_url,
        index_name=REDIS_INDEX_NAME,
        distance_threshold=DISTANCE_THRESHOLD,
        ttl=CACHE_TTL_SECONDS,
        model_name=EMBEDDING_MODEL,
        vectorizer=shared_vectorizer,
    )
    cache_managers[redis_url] = manager
    return manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model once, register Redis nodes, and warm connections."""
    global shared_vectorizer
    redis_nodes = _parse_redis_nodes()

    for node in redis_nodes:
        hash_ring.add(node)
        logger.info("Registered Redis node in hash ring: %s (vnodes=%d)", node, HASH_REPLICAS)

    try:
        logger.info("Pre-loading embedding model: %s", EMBEDDING_MODEL)
        shared_vectorizer = HFTextVectorizer(model=EMBEDDING_MODEL)
    except Exception as exc:
        logger.warning("Failed to pre-load embedding model (will retry lazily): %s", exc)
        shared_vectorizer = None

    for node in redis_nodes:
        try:
            _get_or_init_manager(node)
        except Exception as exc:
            logger.warning("Cache manager init failed for %s (will retry on request): %s", node, exc)

    logger.info(
        "FastAPI gateway ready with %d Redis nodes, %d virtual nodes/node, similarity >= %.2f",
        len(redis_nodes),
        HASH_REPLICAS,
        1.0 - DISTANCE_THRESHOLD,
    )
    yield
    logger.info("FastAPI gateway shutting down")


app = FastAPI(
    title="Distributed Semantic Cache Gateway",
    description="FastAPI gateway with consistent-hash stateful routing across a 3-node Redis cluster",
    version="2.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    """Incoming semantic cache query payload."""

    system_prompt: str = Field(
        default="",
        description="Routing key and cache namespace. Identical system_prompt values route to the same Redis node.",
    )
    query: str = Field(..., min_length=1, description="Natural language query text.")
    user_id: str = Field(default="", description="Optional tracking identifier (does not affect routing).")


class QueryResponse(BaseModel):
    """Semantic cache query response."""

    response: str
    cache_hit: bool
    latency_ms: float
    redis_node: str


@app.post("/query", response_model=QueryResponse)
def handle_query(req: QueryRequest) -> QueryResponse:
    """
    Route a query via consistent hashing to its assigned Redis node and perform
    semantic vector cache lookup (falling back to the LLM on miss).
    """
    routing_key = req.system_prompt if req.system_prompt else req.query
    target_node = hash_ring.get(routing_key)
    if not target_node:
        raise HTTPException(status_code=503, detail="No available Redis nodes in the hash ring")

    try:
        manager = _get_or_init_manager(target_node)
        result = manager.query(system_prompt=req.system_prompt, user_query=req.query)
        return QueryResponse(
            response=result.response,
            cache_hit=result.is_cache_hit,
            latency_ms=round(result.latency_ms, 2),
            redis_node=target_node,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Query failed on node %s: %s", target_node, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gateway internal error: {exc}")


@app.get("/health")
def health_check():
    """Health check endpoint reporting gateway status and cluster topology."""
    return {
        "status": "ok",
        "redis_nodes": hash_ring.nodes(),
        "virtual_nodes_per_node": hash_ring.replicas,
        "similarity_threshold": round(1.0 - DISTANCE_THRESHOLD, 2),
        "embedding_model": EMBEDDING_MODEL,
        "llm_provider": LLM_PROVIDER,
        "llm_model": GEMINI_MODEL if LLM_PROVIDER == "gemini" else None,
    }


@app.get("/stats")
def cluster_stats():
    """Return aggregate and per-node cache hit/miss statistics."""
    per_node = [cache_managers[node].stats() for node in hash_ring.nodes() if node in cache_managers]
    total_hits = sum(s["cache_hits"] for s in per_node)
    total_misses = sum(s["cache_misses"] for s in per_node)
    total_requests = total_hits + total_misses
    hit_rate = (total_hits / total_requests) if total_requests > 0 else 0.0
    return {
        "total_requests": total_requests,
        "cache_hits": total_hits,
        "cache_misses": total_misses,
        "cache_hit_rate": round(hit_rate, 4),
        "llm_calls_saved": total_hits,
        "llm_call_reduction_pct": round(hit_rate * 100, 2),
        "nodes": per_node,
    }
