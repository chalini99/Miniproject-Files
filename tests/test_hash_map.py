"""Unit tests for src.indexing.hash_map."""

import pytest

from src.indexing.hash_map import HashMap


def test_insert_and_retrieve() -> None:
    hm: HashMap[int] = HashMap()
    hm.put("alpha", 1)
    hm.put("beta", 2)

    assert hm.get("alpha") == 1
    assert hm.get("beta") == 2
    assert hm.contains("alpha") is True
    assert "beta" in hm
    assert hm.size() == 2
    assert len(hm) == 2
    assert hm.is_empty() is False


def test_update_existing_key_does_not_duplicate() -> None:
    hm: HashMap[str] = HashMap()
    hm.put("lang", "python3")
    hm.put("lang", "python3.11")

    assert hm.get("lang") == "python3.11"
    assert hm.size() == 1
    assert hm.keys() == ["lang"]


def test_missing_keys_and_remove() -> None:
    hm: HashMap[int] = HashMap()
    hm.put("a", 10)
    hm.put("b", 20)

    assert hm.get("missing") is None
    assert hm.get("missing", default=-1) == -1
    assert hm.contains("missing") is False

    removed = hm.remove("a")
    assert removed == 10
    assert hm.contains("a") is False
    assert hm.size() == 1

    with pytest.raises(KeyError):
        hm.remove("a")


def test_collision_resolution_via_separate_chaining() -> None:
    # Force every key into bucket 0 to exercise linked-list separate chaining.
    hm: HashMap[int] = HashMap(initial_capacity=4, hash_fn=lambda _key: 0)
    hm.put("k1", 100)
    hm.put("k2", 200)
    hm.put("k3", 300)

    assert hm.size() == 3
    assert hm.get("k1") == 100
    assert hm.get("k2") == 200
    assert hm.get("k3") == 300

    # Update middle node and remove head/tail nodes safely.
    hm.put("k2", 250)
    assert hm.get("k2") == 250
    assert hm.remove("k2") == 250
    assert hm.contains("k2") is False
    assert hm.get("k1") == 100
    assert hm.get("k3") == 300


def test_dynamic_resizing_preserves_entries() -> None:
    hm: HashMap[int] = HashMap(initial_capacity=4, load_factor_threshold=0.75)
    assert hm.capacity() == 4

    for idx in range(20):
        hm.put(f"key_{idx}", idx * 10)

    assert hm.capacity() > 4
    assert hm.load_factor() <= 0.75
    assert hm.size() == 20
    for idx in range(20):
        assert hm.get(f"key_{idx}") == idx * 10


def test_large_number_of_entries() -> None:
    hm: HashMap[int] = HashMap(initial_capacity=8)
    count = 2000

    for idx in range(count):
        hm.put(f"term_{idx:05d}", idx)

    assert hm.size() == count
    assert len(hm.keys()) == count
    assert len(hm.values()) == count
    assert len(hm.items()) == count
    for idx in range(count):
        assert hm.get(f"term_{idx:05d}") == idx


def test_clear_and_empty_map_behavior() -> None:
    hm: HashMap[int] = HashMap(initial_capacity=4, load_factor_threshold=0.5)
    assert hm.is_empty() is True
    assert hm.keys() == []
    assert hm.values() == []
    assert hm.items() == []

    for idx in range(10):
        hm.put(f"k{idx}", idx)
    assert hm.capacity() > 4

    hm.clear()
    assert hm.is_empty() is True
    assert hm.size() == 0
    assert hm.capacity() == 4
    assert hm.keys() == []
    assert hm.get("k0") is None


def test_invalid_arguments_raise_clear_errors() -> None:
    with pytest.raises(ValueError):
        HashMap(initial_capacity=0)
    with pytest.raises(ValueError):
        HashMap(load_factor_threshold=0.0)

    hm: HashMap[int] = HashMap()
    with pytest.raises(TypeError):
        hm.put(123, 1)  # type: ignore[arg-type]
