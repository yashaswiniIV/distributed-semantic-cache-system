"""Unit tests for SemanticCacheManager and EvictionPolicy."""
from unittest.mock import MagicMock, patch
import pytest

from semantic_cache import (
    EvictionPolicy,
    SemanticCacheManager,
    SphereLFUPolicy,
)


class TestEvictionPolicyInterface:
    def test_cannot_instantiate_abstract_policy(self):
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            EvictionPolicy()

    def test_sphere_lfu_instantiates(self):
        policy = SphereLFUPolicy()
        assert policy is not None

    def test_sphere_lfu_should_evict_raises_not_implemented(self):
        policy = SphereLFUPolicy()
        with pytest.raises(NotImplementedError):
            policy.should_evict(key="test_key", access_count=5, last_access_ts=0.0)


class TestSemanticCacheManager:
    @patch("semantic_cache.httpx.post")
    def test_real_gemini_provider_returns_generated_text(self, mock_post, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-api-key")
        monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
        mock_post.return_value.raise_for_status = MagicMock()
        mock_post.return_value.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Gemini generated answer"}]
                    }
                }
            ]
        }

        manager = SemanticCacheManager.__new__(SemanticCacheManager)
        result = manager._call_llm(
            system_prompt="You are helpful.",
            user_query="What is Redis?",
        )

        assert result == "Gemini generated answer"
        mock_post.assert_called_once()
        assert "gemini-test" in mock_post.call_args.args[0]
        assert mock_post.call_args.kwargs["headers"]["x-goog-api-key"] == "test-api-key"

    @patch("semantic_cache.HFTextVectorizer")
    @patch("semantic_cache.SemanticCache")
    def test_cache_hit_returns_cached_response_and_updates_stats(
        self, MockSemanticCache, MockVectorizer
    ):
        mock_cache = MagicMock()
        MockSemanticCache.return_value = mock_cache
        mock_cache.check.return_value = [
            {"response": "Machine learning is a subset of AI.", "metadata": {}}
        ]

        manager = SemanticCacheManager(
            redis_url="redis://redis-1:6379",
            distance_threshold=0.2,
        )

        result = manager.query(
            system_prompt="You are a helpful assistant.",
            user_query="What is machine learning?",
        )

        assert result.is_cache_hit is True
        assert result.response == "Machine learning is a subset of AI."
        assert result.redis_node == "redis://redis-1:6379"
        assert result.latency_ms >= 0
        mock_cache.check.assert_called_once()
        mock_cache.store.assert_not_called()

        stats = manager.stats()
        assert stats["cache_hits"] == 1
        assert stats["cache_misses"] == 0
        assert stats["llm_calls_saved"] == 1
        assert stats["cache_hit_rate"] == 1.0

    @patch("semantic_cache.HFTextVectorizer")
    @patch("semantic_cache.SemanticCache")
    def test_cache_miss_calls_llm_and_stores_response(
        self, MockSemanticCache, MockVectorizer
    ):
        mock_cache = MagicMock()
        MockSemanticCache.return_value = mock_cache
        mock_cache.check.return_value = []

        manager = SemanticCacheManager(redis_url="redis://redis-2:6379")

        with patch.object(
            manager, "_call_llm", return_value="Deep learning uses neural networks."
        ) as mock_llm:
            result = manager.query(
                system_prompt="You are a helpful assistant.",
                user_query="Explain deep learning.",
            )

        assert result.is_cache_hit is False
        assert result.response == "Deep learning uses neural networks."
        assert result.redis_node == "redis://redis-2:6379"
        mock_llm.assert_called_once_with(
            system_prompt="You are a helpful assistant.",
            user_query="Explain deep learning.",
        )
        mock_cache.store.assert_called_once()

        stats = manager.stats()
        assert stats["cache_hits"] == 0
        assert stats["cache_misses"] == 1
        assert stats["llm_calls_saved"] == 0

    @patch("semantic_cache.HFTextVectorizer")
    @patch("semantic_cache.SemanticCache")
    def test_shared_vectorizer_skips_reloading_model(
        self, MockSemanticCache, MockVectorizer
    ):
        shared_vec = MagicMock()
        SemanticCacheManager(redis_url="redis://redis-1:6379", vectorizer=shared_vec)
        MockVectorizer.assert_not_called()

    @patch("semantic_cache.HFTextVectorizer")
    @patch("semantic_cache.SemanticCache")
    def test_cache_key_isolates_system_prompts(self, MockSemanticCache, MockVectorizer):
        mock_cache = MagicMock()
        MockSemanticCache.return_value = mock_cache
        mock_cache.check.return_value = []

        manager = SemanticCacheManager(redis_url="redis://redis-3:6379")

        with patch.object(manager, "_call_llm", return_value="answer"):
            manager.query(system_prompt="You are a doctor.", user_query="What is aspirin?")
            manager.query(system_prompt="You are a chef.", user_query="What is aspirin?")

        assert mock_cache.check.call_count == 2
        prompt_0 = mock_cache.check.call_args_list[0].kwargs["prompt"]
        prompt_1 = mock_cache.check.call_args_list[1].kwargs["prompt"]
        assert prompt_0 != prompt_1
