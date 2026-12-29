"""Evaluate train_vision.py checkpoints with the existing metrics.evaluate_vision."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import SceneTwoPairsDataset
from metrics import evaluate_vision
from utils import load_inference_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--data-dir",
        default="/nobackup/proj/disk/midlevel_representations/personal/johanna/data",
    )
    parser.add_argument("--split", default="testdataset")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--occ-threshold", type=float, default=0.20)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Require --batch-size > 0 and --num-workers >= 0")
    if not 0 <= args.occ_threshold <= 1:
        parser.error("Require 0 <= --occ-threshold <= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_inference_model(args.checkpoint, device)
    checkpoint = loaded.checkpoint
    cfg = loaded.training_args
    model = loaded.model
    if not loaded.has_vision_model:
        parser.error("Checkpoint does not contain an image vision model")

    # Same deterministic preprocessing as the inference notebook.
    dataset = SceneTwoPairsDataset(
        root_dir=Path(args.data_dir) / args.split,
        image_size=cfg.get("img_size", 128),
        return_two_pairs=False,
        random_pair=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint.get("epoch"), "Stage:", checkpoint.get("training_stage"))
    print("Dataset:", Path(args.data_dir) / args.split)
    if cfg.get("stage") == "occupancy" or checkpoint.get("training_stage") == "vision_occupancy":
        print("Occupancy-only checkpoint: radius and depth heads have not been trained.")
    return evaluate_vision(model, loader, device, occ_threshold=args.occ_threshold)


if __name__ == "__main__":
    main()
