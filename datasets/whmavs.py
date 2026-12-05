"""WH-MAVS paired 14-class scene-level semantic change detection dataset loader."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .mtsccd import CLIP_MEAN, CLIP_STD, IMG_SUFFIXES, seed_worker

WHMAVS_CLASSES = [
    "administration",
    "commercial",
    "water",
    "farmland",
    "greenspace",
    "transportation",
    "industrial",
    "residential 1",
    "residential 2",
    "residential 3",
    "road",
    "parking",
    "bareland",
    "playground",
]


def _parse_class_id(dirname: str) -> Optional[int]:
    try:
        raw_id = int(dirname.split("-")[0])
    except (ValueError, IndexError):
        return None
    if raw_id == 0 or not (1 <= raw_id <= len(WHMAVS_CLASSES)):
        return None
    return raw_id - 1


def _scan_year_dir(year_dir: Path) -> Dict[str, Tuple[Path, int]]:
    mapping: Dict[str, Tuple[Path, int]] = {}
    for cls_dir in sorted(year_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = _parse_class_id(cls_dir.name)
        if label is None:
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() in IMG_SUFFIXES and img_path.name not in mapping:
                mapping[img_path.name] = (img_path, label)
    return mapping


def _load_tsv_manifest(tsv_path: Path, root: Path) -> List[Tuple[Path, Path, int, int]]:
    rows: List[Tuple[Path, Path, int, int]] = []
    with tsv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append((root / row["path_t1"], root / row["path_t2"], int(row["label_t1"]), int(row["label_t2"])))
    return rows


class WHMAVSDataset(Dataset):
    """Bitemporal WH-MAVS dataset with deterministic 224x224 preprocessing."""

    def __init__(self, pairs: List[Tuple[Path, Path, int, int]], img_size: int = 224, augment: bool = False):
        self.pairs = pairs
        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomVerticalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        p1, p2, y1, y2 = self.pairs[idx]
        im1 = self.transform(Image.open(p1).convert("RGB"))
        im2 = self.transform(Image.open(p2).convert("RGB"))
        return im1, im2, y1, y2


def build_whmavs_dataloaders(
    data_root: str | Path,
    manifest_dir: Optional[str | Path] = None,
    batch_size_train: int = 16,
    batch_size_eval: int = 32,
    img_size: int = 224,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Build train, val, and test DataLoaders for WH-MAVS (via TSV manifests or deterministic MD5 split)."""
    root = Path(data_root)
    splits: Dict[str, List[Tuple[Path, Path, int, int]]] = {}

    if manifest_dir is not None:
        mdir = Path(manifest_dir)
        for sp in ("train", "val", "test"):
            splits[sp] = _load_tsv_manifest(mdir / f"whmavs_seed42_{sp}.tsv", root)
    else:
        y2014 = next((d for d in sorted(root.iterdir()) if d.is_dir() and "2014" in d.name), None)
        y2016 = next((d for d in sorted(root.iterdir()) if d.is_dir() and "2016" in d.name), None)
        if y2014 is None or y2016 is None:
            raise FileNotFoundError(f"Expected 2014 and 2016 directories inside {root}.")
        f14, f16 = _scan_year_dir(y2014), _scan_year_dir(y2016)
        common = sorted(set(f14.keys()) & set(f16.keys()))
        splits = {"train": [], "val": [], "test": []}
        for fname in common:
            bucket = int(hashlib.md5((fname + "42").encode()).hexdigest(), 16) % 100
            item = (f14[fname][0], f16[fname][0], f14[fname][1], f16[fname][1])
            if bucket < 70:
                splits["train"].append(item)
            elif bucket < 85:
                splits["val"].append(item)
            else:
                splits["test"].append(item)

    gen = torch.Generator().manual_seed(seed)
    loaders: Dict[str, DataLoader] = {}
    for sp, rows in splits.items():
        is_train = sp == "train"
        ds = WHMAVSDataset(rows, img_size=img_size, augment=is_train)
        loaders[sp] = DataLoader(
            ds,
            batch_size=batch_size_train if is_train else batch_size_eval,
            shuffle=is_train,
            drop_last=is_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=gen if is_train else None,
        )
    return loaders
