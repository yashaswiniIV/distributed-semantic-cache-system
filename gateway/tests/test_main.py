"""Integration tests for the FastAPI gateway endpoints."""
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

import main
from semantic_cache import CacheResult


@pytest.fixture
def client():
    main.hash_ring.add("redis://redis-1:6379")
    main.hash_ring.add("redis://redis-2:6379")
    main.hash_ring.add("redis://redis-3:6379")
    return TestClient(main.app)


class TestHealthEndpoint:
    def test_health_returns_three_redis_nodes_and_150_vnodes(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert len(data["redis_nodes"]) == 3
        assert data["virtual_nodes_per_node"] == 150
        assert data["similarity_threshold"] == pytest.approx(0.8)


class TestQueryEndpoint:
    def test_query_returns_cache_hit_and_redis_node(self, client):
        mock_manager = MagicMock()
        mock_manager.query.return_value = CacheResult(
            response="Paris is the capital of France.",
            is_cache_hit=True,
            latency_ms=24.5,
            redis_node="redis://redis-1:6379",
        )
        with patch("main._get_or_init_manager", return_value=mock_manager):
            response = client.post(
                "/query",
                json={
                    "system_prompt": "You are a geography expert.",
                    "query": "Capital of France?",
                },
            )
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Paris is the capital of France."
        assert data["cache_hit"] is True
        assert data["latency_ms"] == pytest.approx(24.5, abs=0.1)
        assert data["redis_node"].startswith("redis://redis-")

    def test_query_missing_query_field_returns_422(self, client):
        response = client.post("/query", json={"system_prompt": "You are helpful."})
        assert response.status_code == 422

    def test_query_same_system_prompt_routes_deterministically(self, client):
        mock_manager = MagicMock()
        mock_manager.query.return_value = CacheResult(
            response="Answer",
            is_cache_hit=False,
            latency_ms=180.0,
        )
        with patch("main._get_or_init_manager", return_value=mock_manager):
            nodes = {
                client.post(
                    "/query",
                    json={"system_prompt": "You are a tutor.", "query": f"Question {i}"},
                ).json()["redis_node"]
                for i in range(5)
            }
        assert len(nodes) == 1


class TestStatsEndpoint:
    def test_stats_aggregates_node_metrics(self, client):
        fake_managers = {}
        for i, node in enumerate(main.hash_ring.nodes()):
            m = MagicMock()
            m.stats.return_value = {
                "redis_node": node,
                "total_requests": 100,
                "cache_hits": 68,
                "cache_misses": 32,
                "cache_hit_rate": 0.68,
                "llm_calls_saved": 68,
            }
            fake_managers[node] = m

        with patch.dict(main.cache_managers, fake_managers, clear=True):
            response = client.get("/stats")

        assert response.status_code == 200
        data = response.json()
        assert data["total_requests"] == 300
        assert data["cache_hits"] == 204
        assert data["cache_hit_rate"] == pytest.approx(0.68)
        assert data["llm_call_reduction_pct"] == pytest.approx(68.0)
