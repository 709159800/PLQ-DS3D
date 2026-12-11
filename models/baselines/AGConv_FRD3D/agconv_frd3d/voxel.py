from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def fnv_hash_vec(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array).copy()
    array -= array.min(axis=0)
    array = array.astype(np.uint64, copy=False)
    result = np.full(array.shape[0], np.uint64(14695981039346656037), dtype=np.uint64)
    for column in range(array.shape[1]):
        result *= np.uint64(1099511628211)
        result = np.bitwise_xor(result, array[:, column])
    return result


def voxel_groups(coord: np.ndarray, voxel_size: float):
    discrete = np.floor(np.asarray(coord, dtype=np.float32) / float(voxel_size))
    keys = fnv_hash_vec(discrete)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    _, inverse_sorted, counts = np.unique(
        sorted_keys, return_inverse=True, return_counts=True
    )
    return order, inverse_sorted.astype(np.int32, copy=False), counts.astype(np.int64, copy=False)


def deterministic_seed(relative_path: str, protocol: str) -> int:
    digest = hashlib.sha256(f"{protocol}:{relative_path}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def atomic_save_npy(path: Path, array: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temporary.replace(path)

