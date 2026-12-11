from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "rsrd_official90_v1"
ARCHIVE_ROOT = DATA_ROOT / "metadata" / "source_archive"
ACTIVE_ROOT = DATA_ROOT / "metadata"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def project_relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def main() -> None:
    source_manifest = ARCHIVE_ROOT / "manifest_original.csv"
    source_protocol = ARCHIVE_ROOT / "protocol_original.json"
    rows = []
    with source_manifest.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id = row["sample_id"]
            cache_group = Path(row["cache_path"]).parent.name
            raw_group = Path(row["source_pcd"]).parent.name
            local_cache = DATA_ROOT / "cache" / cache_group / f"{sample_id}.npy"
            local_pcd = DATA_ROOT / "raw_pcd" / raw_group / f"{sample_id}.pcd"
            if not local_cache.is_file() or not local_pcd.is_file():
                raise FileNotFoundError(f"Missing portable sample files for {sample_id}")
            row["cache_path"] = project_relative(local_cache)
            row["source_pcd"] = project_relative(local_pcd)
            rows.append(row)

    ACTIVE_ROOT.mkdir(parents=True, exist_ok=True)
    active_manifest = ACTIVE_ROOT / "manifest.csv"
    with active_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    protocol = json.loads(source_protocol.read_text(encoding="utf-8"))
    protocol["raw_root"] = project_relative(DATA_ROOT / "raw_pcd")
    protocol["cache_root"] = project_relative(DATA_ROOT / "cache")
    protocol["split_root"] = project_relative(DATA_ROOT / "splits")
    protocol["portable_project_root"] = "."
    active_protocol = ACTIVE_ROOT / "protocol.json"
    active_protocol.write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    hashes = {
        name: sha256_file(DATA_ROOT / "splits" / name)
        for name in ("train.txt", "val.txt", "test.txt")
    }
    hashes["manifest.csv"] = sha256_file(active_manifest)
    hashes["protocol.json"] = sha256_file(active_protocol)
    (ACTIVE_ROOT / "sha256.json").write_text(
        json.dumps(hashes, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[PASS] portable metadata rows={len(rows)} root={ACTIVE_ROOT}")


if __name__ == "__main__":
    main()
