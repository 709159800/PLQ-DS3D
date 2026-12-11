import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

from torch.utils.data import DataLoader

from agconv_rsrd.config import RSRDConfig
from agconv_rsrd.dataset import RSRDDataset, S3DISCollate, S3DISSampler


def loader_for(dataset, sampler, workers):
    return DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        collate_fn=S3DISCollate,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def main():
    workers = 4
    config = RSRDConfig(weighted=True)
    config.input_threads = workers
    data_root = ROOT / "data_cache" / "rsrd_official90_v1"
    split_root = ROOT / "data_splits"
    train_dataset = RSRDDataset(
        config, data_root, split_root, "train.txt", "training", use_potentials=True
    )
    val_dataset = RSRDDataset(
        config, data_root, split_root, "val.txt", "validation", use_potentials=True
    )
    train_sampler = S3DISSampler(train_dataset)
    val_sampler = S3DISSampler(val_dataset)
    train_loader = loader_for(train_dataset, train_sampler, workers)
    val_loader = loader_for(val_dataset, val_sampler, workers)
    train_sampler.calibration(train_loader, verbose=True)
    val_sampler.calibration(val_loader, verbose=False)
    print(
        f"[OK] calibration ready: train_batch_limit={int(train_dataset.batch_limit):,}, "
        f"val_batch_limit={int(val_dataset.batch_limit):,}, "
        f"neighbors={train_dataset.neighborhood_limits}"
    )


if __name__ == "__main__":
    main()
