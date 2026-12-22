"""
Core semantic caching module backed by sentence-transformers and Redis vector search.

Request flow for a selected Redis node:
    1. Combine (system_prompt + user_query) to isolate semantic namespaces.
    2. Embed the prompt into a 384-dim vector using ``all-MiniLM-L6-v2``.
    3. Search that node's Redis Stack HNSW vector index (cosine distance <= 0.2,
       equivalent to cosine similarity >= 0.8).
    4. Cache hit  -> return the cached response immediately.
    5. Cache miss -> call Gemini (or the dummy provider), store the response in Redis, return.

EvictionPolicy extension point:
    RedisVL handles TTL expiration by default. ``SphereLFUPolicy`` is provided as
    an extensible stub for kernel density estimation-based eviction.
"""
import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import httpx
from redisvl.extensions.cache.llm import SemanticCache
from redisvl.utils.vectorize import HFTextVectorizer

logger = logging.getLogger(__name__)


@dataclass
class CacheResult:
    """Result of a semantic cache lookup (and LLM call on miss)."""

    response: str
    is_cache_hit: bool
    latency_ms: float
    redis_node: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class EvictionPolicy(ABC):
    """Abstract interface for cache eviction policies."""

    @abstractmethod
    def should_evict(self, key: str, access_count: int, last_access_ts: float) -> bool:
        """Return True if the entry should be evicted, False otherwise."""
        ...

    @abstractmethod
    def record_access(self, key: str) -> None:
        """Record an access to update internal frequency statistics."""
        ...


class SphereLFUPolicy(EvictionPolicy):
    """
    SphereLFU (Spherical Soft Frequency Update) eviction policy stub.

    Planned design:
        Update access frequency across a cosine-distance neighborhood when a
        query hits a cached vector, and use kernel density estimation (KDE) to
        evict low-frequency, low-density peripheral entries first.
    """

    def __init__(self, radius: float = 0.15, bandwidth: float = 0.05) -> None:
        self.radius = radius
        self.bandwidth = bandwidth

    def should_evict(self, key: str, access_count: int, last_access_ts: float) -> bool:
        raise NotImplementedError(
            "SphereLFU.should_evict() is not yet implemented. "
            "Falling back to RedisVL TTL-based eviction."
        )

    def record_access(self, key: str) -> None:
        raise NotImplementedError("SphereLFU.record_access() is not yet implemented.")


class TTLOnlyPolicy(EvictionPolicy):
    """Default eviction policy delegating expiration to RedisVL TTLs."""

    def should_evict(self, key: str, access_count: int, last_access_ts: float) -> bool:
        return False

    def record_access(self, key: str) -> None:
        pass


class SemanticCacheManager:
    """
    Manages semantic caching against a single Redis Stack node.

    Distance threshold note:
        RedisVL uses cosine distance in [0, 2] where smaller means closer.
        ``distance_threshold=0.2`` corresponds to cosine similarity >= 0.8.
    """

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        index_name: str = "llmcache",
        distance_threshold: float = 0.2,
        ttl: int = 3600,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        vectorizer: Optional[HFTextVectorizer] = None,
        eviction_policy: Optional[EvictionPolicy] = None,
    ) -> None:
        self.redis_url = redis_url
        self.index_name = index_name
        self.distance_threshold = distance_threshold
        self.ttl = ttl
        self.eviction_policy = eviction_policy or TTLOnlyPolicy()

        self._stats_lock = threading.Lock()
        self._hits = 0
        self._misses = 0

        if vectorizer is None:
            vectorizer = HFTextVectorizer(model=model_name)

        self._cache = SemanticCache(
            name=index_name,
            redis_url=redis_url,
            vectorizer=vectorizer,
            distance_threshold=distance_threshold,
            ttl=ttl,
        )

        logger.info(
            "SemanticCacheManager initialized for %s (threshold=%.2f, ttl=%ds, model=%s)",
            redis_url,
            distance_threshold,
            ttl,
            model_name,
        )

    def query(self, system_prompt: str, user_query: str) -> CacheResult:
        """
        Look up a semantically similar cached response or invoke the LLM on miss.

        Args:
            system_prompt: System instruction used as both routing key and cache namespace.
            user_query: Natural language user prompt.

        Returns:
            CacheResult with response text, hit flag, latency in ms, and node URL.
        """
        start_ts = time.monotonic()

        # Include system_prompt so different roles never share cached answers.
        cache_prompt = f"{system_prompt}\n\n{user_query}" if system_prompt else user_query

        hits = self._cache.check(prompt=cache_prompt, num_results=1)

        if hits:
            latency_ms = (time.monotonic() - start_ts) * 1000
            with self._stats_lock:
                self._hits += 1
            logger.info(
                "cache hit node=%s latency_ms=%.1f query=%r",
                self.redis_url,
                latency_ms,
                user_query[:50],
            )
            return CacheResult(
                response=hits[0]["response"],
                is_cache_hit=True,
                latency_ms=latency_ms,
                redis_node=self.redis_url,
                metadata=hits[0].get("metadata", {}),
            )

        logger.info(
            "cache miss node=%s query=%r — calling LLM",
            self.redis_url,
            user_query[:50],
        )
        llm_response = self._call_llm(
            system_prompt=system_prompt,
            user_query=user_query,
        )

        self._cache.store(
            prompt=cache_prompt,
            response=llm_response,
            metadata={"system_prompt": system_prompt[:128]},
        )

        total_latency_ms = (time.monotonic() - start_ts) * 1000
        with self._stats_lock:
            self._misses += 1

        return CacheResult(
            response=llm_response,
            is_cache_hit=False,
            latency_ms=total_latency_ms,
            redis_node=self.redis_url,
        )

    def stats(self) -> Dict[str, Any]:
        """Return cache hit/miss metrics for this Redis node."""
        with self._stats_lock:
            hits = self._hits
            misses = self._misses
        total = hits + misses
        hit_rate = (hits / total) if total > 0 else 0.0
        return {
            "redis_node": self.redis_url,
            "total_requests": total,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": round(hit_rate, 4),
            "llm_calls_saved": hits,
        }

    def _call_llm(self, system_prompt: str, user_query: str) -> str:
        """
        Invoke Gemini when configured; otherwise use the deterministic dummy provider.
        """
        gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_api_key:
            model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
            timeout_seconds = float(os.getenv("GEMINI_TIMEOUT_SECONDS", "30"))
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model}:generateContent"
            )
            payload: Dict[str, Any] = {
                "contents": [{"parts": [{"text": user_query}]}],
            }
            if system_prompt:
                payload["system_instruction"] = {
                    "parts": [{"text": system_prompt}]
                }

            response = httpx.post(
                url,
                headers={"x-goog-api-key": gemini_api_key},
                json=payload,
                timeout=timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise RuntimeError("Gemini returned no response candidates")
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response")
            return text

        simulated_ms = float(os.getenv("DUMMY_LLM_LATENCY_MS", "150"))
        logger.debug("Using dummy LLM implementation (sleep %.0fms).", simulated_ms)
        if simulated_ms > 0:
            time.sleep(simulated_ms / 1000.0)
        return (
            f"[DUMMY LLM RESPONSE] "
            f"Query: '{user_query[:80]}' | "
            f"System: '{system_prompt[:40]}'"
        )
