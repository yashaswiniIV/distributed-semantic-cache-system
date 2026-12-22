"""Unit tests for the FNV-1a consistent hash ring."""
import pytest
from consistent_hash import ConsistentHash


class TestConsistentHash:
    def test_same_key_routes_to_same_node(self):
        ring = ConsistentHash(replicas=150)
        ring.add("redis://redis-1:6379")
        ring.add("redis://redis-2:6379")
        ring.add("redis://redis-3:6379")

        key = "You are a helpful assistant."
        first = ring.get(key)
        assert first in {
            "redis://redis-1:6379",
            "redis://redis-2:6379",
            "redis://redis-3:6379",
        }
        for _ in range(100):
            assert ring.get(key) == first

    def test_empty_ring_returns_empty_string(self):
        ring = ConsistentHash(replicas=150)
        assert ring.get("any key") == ""

    def test_add_is_idempotent(self):
        ring = ConsistentHash(replicas=150)
        ring.add("redis://redis-1:6379")
        ring.add("redis://redis-1:6379")
        assert ring.nodes() == ["redis://redis-1:6379"]

    def test_remove_reroutes_keys_to_remaining_nodes(self):
        ring = ConsistentHash(replicas=150)
        ring.add("redis://redis-1:6379")
        ring.add("redis://redis-2:6379")
        ring.add("redis://redis-3:6379")
        ring.remove("redis://redis-2:6379")

        for i in range(100):
            node = ring.get(f"prompt-{i}")
            assert node in {"redis://redis-1:6379", "redis://redis-3:6379"}

    def test_distribution_across_three_nodes_is_balanced(self):
        ring = ConsistentHash(replicas=150)
        nodes = [
            "redis://redis-1:6379",
            "redis://redis-2:6379",
            "redis://redis-3:6379",
        ]
        for node in nodes:
            ring.add(node)

        counts = {node: 0 for node in nodes}
        total = 1500
        for i in range(total):
            counts[ring.get(f"system_prompt_{i}")] += 1

        for node, count in counts.items():
            ratio = count / total
            assert 0.20 <= ratio <= 0.47, f"Unbalanced ratio {ratio:.2f} for {node}"

    def test_invalid_replicas_raises_value_error(self):
        with pytest.raises(ValueError):
            ConsistentHash(replicas=0)
