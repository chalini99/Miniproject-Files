"""Custom Hash Map implementation using separate chaining and dynamic resizing."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Generic, TypeVar

V = TypeVar("V")
T = TypeVar("T")

FNV_OFFSET_BASIS = 14695981039346656037
FNV_PRIME = 1099511628211
UINT64_MASK = 0xFFFFFFFFFFFFFFFF


def fnv1a_hash(key: str) -> int:
    """Compute a deterministic 64-bit FNV-1a hash for a UTF-8 string key."""
    if not isinstance(key, str):
        raise TypeError(f"HashMap keys must be str, got {type(key).__name__}.")

    hash_value = FNV_OFFSET_BASIS
    for byte in key.encode("utf-8"):
        hash_value ^= byte
        hash_value = (hash_value * FNV_PRIME) & UINT64_MASK
    return hash_value


class _ChainNode(Generic[V]):
    """Singly linked list node storing a key-value entry inside a bucket."""

    __slots__ = ("key", "next", "value")

    def __init__(
        self,
        key: str,
        value: V,
        next_node: _ChainNode[V] | None = None,
    ) -> None:
        self.key: str = key
        self.value: V = value
        self.next: _ChainNode[V] | None = next_node


class HashMap(Generic[V]):
    """Custom hash table with linked-list separate chaining and dynamic resizing.

    Key-value pairs are stored in a Python ``list`` of bucket heads rather than
    an internal Python ``dict``. Collisions within the same bucket are resolved
    via singly linked ``_ChainNode`` chains. When the load factor exceeds
    ``load_factor_threshold``, the bucket array doubles in capacity and all
    existing entries are rehashed.
    """

    def __init__(
        self,
        initial_capacity: int = 16,
        load_factor_threshold: float = 0.75,
        hash_fn: Callable[[str], int] | None = None,
    ) -> None:
        if initial_capacity < 1:
            raise ValueError("initial_capacity must be at least 1.")
        if not (0.0 < load_factor_threshold <= 1.0):
            raise ValueError("load_factor_threshold must be in (0.0, 1.0].")

        self._initial_capacity: int = initial_capacity
        self._capacity: int = initial_capacity
        self._load_factor_threshold: float = load_factor_threshold
        self._hash_fn: Callable[[str], int] = hash_fn or fnv1a_hash
        self._buckets: list[_ChainNode[V] | None] = [None] * self._capacity
        self._size: int = 0

    def _validate_key(self, key: str) -> None:
        if not isinstance(key, str):
            raise TypeError(f"HashMap keys must be str, got {type(key).__name__}.")

    def _bucket_index(self, key: str, capacity: int | None = None) -> int:
        self._validate_key(key)
        target_capacity = self._capacity if capacity is None else capacity
        return (self._hash_fn(key) & UINT64_MASK) % target_capacity

    def _rehash(self, new_capacity: int) -> None:
        """Resize the bucket array to ``new_capacity`` and re-insert all nodes."""
        new_buckets: list[_ChainNode[V] | None] = [None] * new_capacity
        for head in self._buckets:
            node = head
            while node is not None:
                next_node = node.next
                new_idx = self._bucket_index(node.key, capacity=new_capacity)
                node.next = new_buckets[new_idx]
                new_buckets[new_idx] = node
                node = next_node
        self._buckets = new_buckets
        self._capacity = new_capacity

    def put(self, key: str, value: V) -> None:
        """Insert a new key-value pair or update the value for an existing key.

        Average time complexity: O(1) amortized; worst case O(n) on heavy collision.
        """
        idx = self._bucket_index(key)
        node = self._buckets[idx]
        while node is not None:
            if node.key == key:
                node.value = value
                return
            node = node.next

        # Resize before inserting a new entry if the threshold would be exceeded.
        if (self._size + 1) / self._capacity > self._load_factor_threshold:
            self._rehash(self._capacity * 2)
            idx = self._bucket_index(key)

        self._buckets[idx] = _ChainNode(key=key, value=value, next_node=self._buckets[idx])
        self._size += 1

    def get(self, key: str, default: T | None = None) -> V | T | None:
        """Return the value associated with ``key``, or ``default`` if absent.

        Average time complexity: O(1).
        """
        idx = self._bucket_index(key)
        node = self._buckets[idx]
        while node is not None:
            if node.key == key:
                return node.value
            node = node.next
        return default

    def remove(self, key: str) -> V:
        """Remove ``key`` and return its stored value; raise KeyError if missing.

        Average time complexity: O(1).
        """
        idx = self._bucket_index(key)
        prev: _ChainNode[V] | None = None
        node = self._buckets[idx]

        while node is not None:
            if node.key == key:
                if prev is None:
                    self._buckets[idx] = node.next
                else:
                    prev.next = node.next
                self._size -= 1
                return node.value
            prev = node
            node = node.next

        raise KeyError(f"Key not found in HashMap: {key!r}")

    def contains(self, key: str) -> bool:
        """Return True if ``key`` exists in the HashMap, else False. O(1) average."""
        idx = self._bucket_index(key)
        node = self._buckets[idx]
        while node is not None:
            if node.key == key:
                return True
            node = node.next
        return False

    def keys(self) -> list[str]:
        """Return all stored keys in bucket traversal order. O(capacity + n)."""
        result: list[str] = []
        for head in self._buckets:
            node = head
            while node is not None:
                result.append(node.key)
                node = node.next
        return result

    def values(self) -> list[V]:
        """Return all stored values in bucket traversal order. O(capacity + n)."""
        result: list[V] = []
        for head in self._buckets:
            node = head
            while node is not None:
                result.append(node.value)
                node = node.next
        return result

    def items(self) -> list[tuple[str, V]]:
        """Return all ``(key, value)`` pairs in bucket traversal order. O(capacity + n)."""
        result: list[tuple[str, V]] = []
        for head in self._buckets:
            node = head
            while node is not None:
                result.append((node.key, node.value))
                node = node.next
        return result

    def size(self) -> int:
        """Return the number of key-value pairs stored in the HashMap. O(1)."""
        return self._size

    def is_empty(self) -> bool:
        """Return True if the HashMap contains zero entries. O(1)."""
        return self._size == 0

    def clear(self) -> None:
        """Remove all entries and reset bucket capacity to initial_capacity."""
        self._capacity = self._initial_capacity
        self._buckets = [None] * self._capacity
        self._size = 0

    def capacity(self) -> int:
        """Return the current number of buckets allocated."""
        return self._capacity

    def load_factor(self) -> float:
        """Return current load factor (size / capacity)."""
        return self._size / self._capacity

    def __len__(self) -> int:
        return self._size

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self.contains(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __repr__(self) -> str:
        return (
            f"HashMap(size={self._size}, capacity={self._capacity}, "
            f"load_factor={self.load_factor():.3f})"
        )
