"""MtSCCD-LUCD paired scene-level semantic change detection dataset loader."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

MTSCCD_CLASSES = [
    "residential land",
    "public service and commercial land",
    "educational land",
    "industrial land",
    "transportation land",
    "agricultural land",
    "water body",
    "green space",
    "woodland",
    "bare land",
]

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_FILENAME_RE = re.compile(r"^([a-zA-Z]+)_(\d{6})_(\d+)_(\d+)_(\d+)\.[^.]+$")


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def parse_mtsccd_filename(filename: str) -> Optional[Tuple[str, int]]:
    """Parse ``xx_yyyymm_nx_ny_c.ext`` into ``(pair_key, zero_indexed_label)``."""
    match = _FILENAME_RE.match(filename)
    if match is None:
        return None
    city, _, nx, ny, raw_cls = match.groups()
    label = int(raw_cls) - 1
    if not (0 <= label < len(MTSCCD_CLASSES)):
        return None
    return f"{city}_{nx}_{ny}", label


class MtSCCDDataset(Dataset):
    """Paired T1/T2 dataset expecting ``Time1/`` and ``Time2/`` subdirectories."""

    def __init__(
        self,
        t1_dir: str | Path,
        t2_dir: str | Path,
        img_size: int = 224,
        augment: bool = False,
    ):
        self.t1_dir = Path(t1_dir)
        self.t2_dir = Path(t2_dir)
        self.augment = augment
        self.geo_tf, self.color_tf, self.final_tf = self._build_transforms(img_size, augment)
        self.pairs = self._match_pairs()

    @staticmethod
    def _build_transforms(img_size: int, augment: bool):
        final = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)]
        )
        if not augment:
            return transforms.Resize((img_size, img_size)), None, final
        geo = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ]
        )
        color = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.03)
        return geo, color, final

    def _match_pairs(self) -> List[Tuple[Path, Path, int, int]]:
        t1_map: Dict[str, Tuple[Path, int]] = {}
        for f in sorted(self.t1_dir.iterdir()):
            if f.suffix.lower() not in IMG_SUFFIXES:
                continue
            parsed = parse_mtsccd_filename(f.name)
            if parsed is not None:
                t1_map[parsed[0]] = (f, parsed[1])

        pairs: List[Tuple[Path, Path, int, int]] = []
        for f in sorted(self.t2_dir.iterdir()):
            if f.suffix.lower() not in IMG_SUFFIXES:
                continue
            parsed = parse_mtsccd_filename(f.name)
            if parsed is not None and parsed[0] in t1_map:
                t1_path, y1 = t1_map[parsed[0]]
                pairs.append((t1_path, f, y1, parsed[1]))
        if not pairs:
            raise RuntimeError(f"No matched image pairs found under {self.t1_dir} and {self.t2_dir}.")
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        p1, p2, y1, y2 = self.pairs[idx]
        im1 = Image.open(p1).convert("RGB")
        im2 = Image.open(p2).convert("RGB")

        if self.augment:
            seed = random.randint(0, 2**31 - 1)
            random.seed(seed)
            torch.manual_seed(seed)
            im1 = self.geo_tf(im1)
            random.seed(seed)
            torch.manual_seed(seed)
            im2 = self.geo_tf(im2)
            im1 = self.color_tf(im1)
            im2 = self.color_tf(im2)
        else:
            im1 = self.geo_tf(im1)
            im2 = self.geo_tf(im2)

        return self.final_tf(im1), self.final_tf(im2), y1, y2


def build_mtsccd_dataloaders(
    data_root: str | Path,
    batch_size_train: int = 16,
    batch_size_eval: int = 32,
    img_size: int = 224,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, DataLoader]:
    """Build train, val, test_a, and test_b DataLoaders from ``MtSCCD_LUCD`` root."""
    root = Path(data_root)
    split_dirs = {
        "train": root / "Train",
        "val": root / "Validation",
        "test_a": root / "Test" / "Test_A",
        "test_b": root / "Test" / "Test_B",
    }
    gen = torch.Generator().manual_seed(seed)
    loaders: Dict[str, DataLoader] = {}
    for split, sdir in split_dirs.items():
        is_train = split == "train"
        ds = MtSCCDDataset(sdir / "Time1", sdir / "Time2", img_size=img_size, augment=is_train)
        loaders[split] = DataLoader(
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
