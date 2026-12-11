from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["Background", "Defect"]
EXPECTED_SPLIT_HASHES = {
    "train.txt": "84A4F1EF4B4748932F292F7B53E16DC77E58C1B90890E9C4664F6D75B7CBD0ED",
    "val.txt": "C881F9A91EFD3B531B49E66259B4196C348137CD5F2751AB3E8D0CE5A41221D8",
    "test.txt": "6BF589AE2A5CA4D1D439A7F54D9F26580719001B8C05AE9E13D4FD3D2EF8759B",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path) -> List[str]:
    expected = EXPECTED_SPLIT_HASHES.get(path.name)
    actual = file_sha256(path)
    if expected and actual.lower() != expected.lower():
        raise RuntimeError(
            f"Frozen split hash mismatch for {path}: expected={expected}, actual={actual}"
        )
    sample_ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(f"Duplicate sample IDs in {path}")
    return sample_ids


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    normalized = xyz.astype(np.float32, copy=True)
    normalized -= normalized.min(axis=0, keepdims=True)
    span = normalized.max(axis=0, keepdims=True)
    span[span < 1.0e-6] = 1.0
    normalized /= span
    return normalized


class CPS3DSegDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        manifest: str,
        training: bool,
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root)
        self.manifest = Path(manifest)
        self.training = bool(training)
        self.seed = int(seed)
        self.epoch = 0
        self.sample_ids = read_manifest(self.manifest)
        self.files = [
            self.data_root / "raw" / f"{sample_id}.npy"
            for sample_id in self.sample_ids
        ]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} CPS3D-Seg arrays, first: {missing[0]}"
            )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.files[index]
        array = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError(f"Expected (N,4) XYZ/label in {path}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite value in {path}")
        raw_xyz = array[:, :3].astype(np.float32, copy=True)
        labels = array[:, 3].astype(np.int64, copy=False)
        if labels.size == 0 or labels.min() < 0 or labels.max() > 1:
            raise ValueError(f"Labels outside 0/1 in {path}")

        xyz = normalize_xyz(raw_xyz)
        if self.training:
            rng = np.random.default_rng(
                self.seed + self.epoch * 1_000_003 + index
            )
            if rng.random() < 0.5:
                xyz[:, 0] *= -1
            if rng.random() < 0.5:
                xyz[:, 1] *= -1
            xyz *= np.float32(rng.uniform(0.9, 1.1))
            xyz += rng.normal(0.0, 0.1, size=(1, 3)).astype(np.float32)

        return {
            "points": torch.from_numpy(np.ascontiguousarray(xyz)),
            "raw_xyz": torch.from_numpy(raw_xyz),
            "labels": torch.from_numpy(labels.copy()),
            "path": str(path),
            "sample_id": self.sample_ids[index],
        }


def list_collate(batch: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return batch
