"""Evaluate standalone pose-only or joint-model checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import SceneTwoPairsDataset
from metrics import evaluate_pose
from utils import load_inference_model, predict_pose_batch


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
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Require --batch-size > 0 and --num-workers >= 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = load_inference_model(args.checkpoint, device)
    checkpoint = loaded.checkpoint
    cfg = loaded.training_args
    model = loaded.model
    pose_only = loaded.is_pose_only_checkpoint
    if not loaded.has_trained_pose:
        parser.error("Checkpoint does not contain a trained pose head")

    if pose_only:
        from train_pose_only import MatchedCylinderDataset, collate_pairs

        dataset = MatchedCylinderDataset(
            Path(args.data_dir) / args.split,
            loaded.model_kwargs["fov_degrees"],
            cfg.get("occ_thresh", 0.5),
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_pairs,
            pin_memory=device.type == "cuda",
        )
    else:
        dataset = SceneTwoPairsDataset(
            root_dir=Path(args.data_dir) / args.split,
            image_size=cfg.get("img_size", 128),
            return_two_pairs=False,
            return_fov=True,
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
    if pose_only:
        print("Matching: GT cylinder IDs, same as pose_only training.")
        result = evaluate_pose(model, loader, device, predict_batch=predict_pose_batch)
    else:
        print("Matching: GT bins and GT IDs; radius and depth are predicted.")
        result = evaluate_pose(model, loader, device)

    for key, value in result.items():
        if isinstance(value, (int, float, str)):
            print(f"{key}: {value}")
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            key: value.tolist() if hasattr(value, "tolist") else value
            for key, value in result.items()
        }
        args.output_json.write_text(json.dumps(serializable, indent=2) + "\n")
        print("Metrics saved:", args.output_json)
    return result


if __name__ == "__main__":
    main()
