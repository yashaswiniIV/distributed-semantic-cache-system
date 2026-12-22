"""
Thread-safe Consistent Hash Ring implementation using FNV-1a 32-bit hashing.

Why consistent hashing?
    Naive modulo routing (hash(key) % N) remaps most keys whenever a cache node
    is added or removed, causing cache thrashing. Consistent hashing with
    virtual nodes remaps only ~1/N keys on topology changes and ensures that
    requests sharing the same system_prompt always route to the same Redis node,
    keeping per-node semantic caches warm as the cluster scales.
"""
from bisect import bisect_left
import threading
from typing import Dict, List, Set


def _fnv1a_32(key: str) -> int:
    """Compute a 32-bit FNV-1a hash for the given string."""
    h = 0x811C9DC5
    for byte in key.encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


class ConsistentHash:
    """
    Thread-safe consistent hash ring with configurable virtual nodes.

    Each physical node (e.g., ``redis://redis-1:6379``) is expanded into
    ``replicas`` virtual nodes distributed across the 32-bit hash ring so
    traffic is balanced evenly across the Redis cluster.
    """

    def __init__(self, replicas: int = 150) -> None:
        if replicas <= 0:
            raise ValueError("replicas must be a positive integer")
        self.replicas = replicas
        self._ring: Dict[int, str] = {}
        self._keys: List[int] = []
        self._nodes: Set[str] = set()
        self._lock = threading.RLock()

    def add(self, node: str) -> None:
        """Add a physical node and its virtual nodes to the ring (idempotent)."""
        with self._lock:
            if node in self._nodes:
                return
            self._nodes.add(node)
            for i in range(self.replicas):
                h = _fnv1a_32(f"{i}-{node}")
                self._ring[h] = node
                self._keys.append(h)
            self._keys.sort()

    def remove(self, node: str) -> None:
        """Remove a physical node and all of its virtual nodes from the ring."""
        with self._lock:
            if node not in self._nodes:
                return
            self._nodes.remove(node)
            to_remove = {_fnv1a_32(f"{i}-{node}") for i in range(self.replicas)}
            for h in to_remove:
                if self._ring.get(h) == node:
                    del self._ring[h]
            self._keys = [k for k in self._keys if k in self._ring]

    def get(self, key: str) -> str:
        """
        Return the target node URL for ``key``.

        Returns an empty string if the ring has no registered nodes.
        """
        with self._lock:
            if not self._keys:
                return ""
            h = _fnv1a_32(key)
            idx = bisect_left(self._keys, h)
            if idx == len(self._keys):
                idx = 0
            return self._ring[self._keys[idx]]

    def nodes(self) -> List[str]:
        """Return a sorted list of currently registered physical nodes."""
        with self._lock:
            return sorted(self._nodes)
