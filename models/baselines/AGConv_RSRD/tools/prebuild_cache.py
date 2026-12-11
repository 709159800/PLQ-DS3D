import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

from agconv_rsrd.config import RSRDConfig
from agconv_rsrd.dataset import RSRDDataset


def main():
    started = time.perf_counter()
    config = RSRDConfig(weighted=True)
    config.input_threads = 0
    data_root = ROOT / "data_cache" / "rsrd_official90_v1"
    split_root = ROOT / "data_splits"
    specifications = [
        ("train.txt", "training"),
        ("val.txt", "validation"),
        ("test.txt", "test"),
    ]
    for split_file, set_name in specifications:
        split_started = time.perf_counter()
        dataset = RSRDDataset(
            config,
            data_root,
            split_root,
            split_file,
            set_name,
            use_potentials=False,
        )
        raw = sum(len(labels) for labels in dataset.validation_labels)
        voxels = sum(tree.data.shape[0] for tree in dataset.input_trees)
        print(
            f"[OK] {split_file}: clouds={len(dataset.files)}, "
            f"voxels={voxels:,}, eval_raw_points={raw:,}, "
            f"seconds={time.perf_counter() - split_started:.1f}"
        )
    print(f"[OK] all AGConv RSRD caches ready in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
