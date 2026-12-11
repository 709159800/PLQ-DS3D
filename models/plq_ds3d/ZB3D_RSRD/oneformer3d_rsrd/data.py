from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["Background", "BumpPothole"]
EXPECTED_SPLIT_HASHES = {
    "train.txt": "B8BAC0F252E59E691B660BF50792066B43F5BEB2F87C95D0DBAB43CE296569C2",
    "val.txt": "951A6DA73483049DF743911665719861CD09A158E783841BFF00431E95F41110",
    "test.txt": "C153840CA8FE45A77535D8611CC67F5570133D3274787953661D3E918D251A23",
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
    relative_paths = [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(relative_paths) != len(set(relative_paths)):
        raise RuntimeError(f"Duplicate sample paths in {path}")
    return relative_paths


class RSRDDataset(Dataset):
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
        self.relative_paths = read_manifest(self.manifest)
        self.files = [self.data_root / path for path in self.relative_paths]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} frozen RSRD arrays, first: {missing[0]}"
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

        xyz = raw_xyz.copy()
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
            "sample_id": Path(self.relative_paths[index]).stem,
        }


def list_collate(batch: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return batch

