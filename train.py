"""Unified CLI trainer for Joint Transition Scoring, Independent Bi-Temporal Classification,
and Explicit Binary Cascade models. Saves validation/test C x C score matrices without
hardcoded machine paths.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from calibration import compute_sscd_metrics  # noqa: E402
from datasets import (  # noqa: E402
    MTSCCD_CLASSES,
    WHMAVS_CLASSES,
    build_mtsccd_dataloaders,
    build_whmavs_dataloaders,
)
from models import (  # noqa: E402
    CLIPExplicitCascade,
    CLIPJoint,
    ResNet50ExplicitCascade,
    ResNet50FT,
    SiameseResNet18FT,
    compute_two_stage_loss,
    create_clip_pcf,
)
from models.clip_pcf.model import compute_ranking_loss  # noqa: E402
from models.clip_pcf.prompt_head import apply_prompt_perturbation  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_score_split(model: nn.Module, loader, model_name: str, num_classes: int, device: torch.device) -> Dict[str, np.ndarray]:
    """Run inference over a split and return C x C score matrix ``[N, C*C]`` plus labels."""
    model.eval()
    scores_list, bin_list, y1_list, y2_list = [], [], [], []
    for im1, im2, y1, y2 in loader:
        im1, im2 = im1.to(device, non_blocking=True), im2.to(device, non_blocking=True)
        if model_name == "clip_pcf":
            sc = model.predict_all_pair_scores(im1, im2)
        elif model_name == "clip_joint":
            sc = model(im1, im2)
        elif model_name in ("resnet50_ft", "siamese_r18_ft"):
            l1, l2 = model(im1, im2)
            sc = (l1.unsqueeze(2) + l2.unsqueeze(1)).reshape(-1, num_classes * num_classes)
        elif model_name == "clip_cascade":
            b_log, sc = model(im1, im2)
            bin_list.append(b_log.cpu().numpy())
        elif model_name == "resnet50_cascade":
            b_log, l1, l2 = model(im1, im2)
            sc = (l1.unsqueeze(2) + l2.unsqueeze(1)).reshape(-1, num_classes * num_classes)
            bin_list.append(b_log.cpu().numpy())
        else:
            raise ValueError(model_name)

        scores_list.append(sc.cpu().numpy().astype(np.float32))
        y1_list.append(y1.numpy().astype(np.int64))
        y2_list.append(y2.numpy().astype(np.int64))

    out = {
        "scores": np.concatenate(scores_list, axis=0),
        "gt_t1": np.concatenate(y1_list, axis=0),
        "gt_t2": np.concatenate(y2_list, axis=0),
    }
    if bin_list:
        out["bin_logits"] = np.concatenate(bin_list, axis=0).astype(np.float32)
    return out


def build_model(args, scene_classes, device):
    num_classes = len(scene_classes)
    if args.model in ("clip_pcf", "clip_joint", "clip_cascade"):
        import clip  # type: ignore

        clip_ref = args.clip_weights or "ViT-B/16"
        clip_model, _ = clip.load(clip_ref, device=device, jit=False)
        if args.model == "clip_pcf":
            return create_clip_pcf(clip_model, scene_classes, clip.tokenize).to(device)
        if args.model == "clip_joint":
            return CLIPJoint(clip_model.visual, num_classes).to(device)
        return CLIPExplicitCascade(clip_model.visual, num_classes).to(device)

    if args.model == "resnet50_ft":
        return ResNet50FT(num_classes).to(device)
    if args.model == "siamese_r18_ft":
        return SiameseResNet18FT(num_classes, frozen=False).to(device)
    if args.model == "resnet50_cascade":
        return ResNet50ExplicitCascade(num_classes).to(device)
    raise ValueError(f"Unsupported model: {args.model}")


def parse_args():
    p = argparse.ArgumentParser(description="Train SSCD model and export C x C score matrices.")
    p.add_argument("--dataset", choices=("mtsccd", "whmavs"), required=True)
    p.add_argument("--data_root", type=Path, required=True, help="Root folder containing dataset images.")
    p.add_argument("--manifest_dir", type=Path, default=None, help="Optional WH-MAVS TSV split manifest folder.")
    p.add_argument(
        "--model",
        choices=(
            "clip_pcf",
            "clip_joint",
            "resnet50_ft",
            "siamese_r18_ft",
            "clip_cascade",
            "resnet50_cascade",
        ),
        required=True,
    )
    p.add_argument("--clip_weights", type=str, default=None, help="CLIP model name or local ViT-B-16.pt path.")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr_prompt", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--prompt_perturb_p", type=float, default=0.0, help="CLIP-PCF training prompt perturbation p.")
    p.add_argument("--use_ts_loss", action="store_true", help="Add BCE(P_chg, I[y1!=y2]) control during training.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "mtsccd":
        classes = MTSCCD_CLASSES
        loaders = build_mtsccd_dataloaders(args.data_root, batch_size_train=args.batch_size, seed=args.seed)
    else:
        classes = WHMAVS_CLASSES
        loaders = build_whmavs_dataloaders(
            args.data_root, manifest_dir=args.manifest_dir, batch_size_train=args.batch_size, seed=args.seed
        )
    num_classes = len(classes)

    model = build_model(args, classes, device)
    param_groups = (
        model.get_param_groups(args.lr, args.lr_prompt)
        if hasattr(model, "get_param_groups")
        else [p for p in model.parameters() if p.requires_grad]
    )
    optimizer = AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_jk = -1.0
    best_path = args.output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        for im1, im2, y1, y2 in loaders["train"]:
            im1, im2 = im1.to(device, non_blocking=True), im2.to(device, non_blocking=True)
            y1, y2 = y1.to(device, non_blocking=True).long(), y2.to(device, non_blocking=True).long()
            optimizer.zero_grad()

            if args.model == "clip_pcf":
                c1, c2 = apply_prompt_perturbation(y1, y2, num_classes, args.prompt_perturb_p)
                l1, l2, f1, f2, df = model.forward_with_feats(im1, im2, c1, c2)
                loss = ce(l1, y1) + ce(l2, y2)
                if epoch > 4:
                    loss = loss + 0.1 * compute_ranking_loss(model, f1, f2, df, y1, y2, num_classes)
            elif args.model == "clip_joint":
                logits = model(im1, im2)
                loss = (
                    compute_two_stage_loss(logits, y1, y2, num_classes, joint=True)
                    if args.use_ts_loss
                    else ce(logits, y1 * num_classes + y2)
                )
            elif args.model in ("resnet50_ft", "siamese_r18_ft"):
                l1, l2 = model(im1, im2)
                loss = (
                    compute_two_stage_loss((l1, l2), y1, y2, num_classes, joint=False)
                    if args.use_ts_loss
                    else (ce(l1, y1) + ce(l2, y2))
                )
            elif args.model == "clip_cascade":
                b_log, s_log = model(im1, im2)
                loss = ce(s_log, y1 * num_classes + y2) + F.binary_cross_entropy_with_logits(b_log, (y1 != y2).float())
            elif args.model == "resnet50_cascade":
                b_log, l1, l2 = model(im1, im2)
                loss = ce(l1, y1) + ce(l2, y2) + F.binary_cross_entropy_with_logits(b_log, (y1 != y2).float())
            else:
                raise ValueError(args.model)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()
        val_z = extract_score_split(model, loaders["val"], args.model, num_classes, device)
        val_m = compute_sscd_metrics(val_z["scores"].argmax(1), val_z["gt_t1"], val_z["gt_t2"], num_classes)
        if val_m["jk"] > best_jk:
            best_jk = val_m["jk"]
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    for sp, ld in loaders.items():
        if sp == "train":
            continue
        z = extract_score_split(model, ld, args.model, num_classes, device)
        np.savez_compressed(args.output_dir / f"{sp}_scores.npz", **z)
    print(f"Finished {args.model} ({args.dataset}, seed={args.seed}); exported score matrices to {args.output_dir}")


if __name__ == "__main__":
    main()
