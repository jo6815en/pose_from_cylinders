"""Evaluate standalone pose-only or joint-model checkpoints."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import SceneTwoPairsDataset
from metrics import evaluate_pose
from model import MatchedPairPoseModel, PairImageCylinderModel


def predict_pose_only_batch(model, batch, device):
    pairs, valid, target, _fov, original_indices = batch
    prediction = model(
        pairs.to(device, non_blocking=True), valid.to(device, non_blocking=True)
    )
    return prediction, target, original_indices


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
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("args", {})
    state = checkpoint["model_state_dict"]
    pose_only = "token_mlp.0.weight" in state

    if pose_only:
        model_cfg = checkpoint["model_config"]
        model = MatchedPairPoseModel(**model_cfg)
        # Older pose-only checkpoints included an unused auxiliary FOV head.
        pose_state = {k: v for k, v in state.items() if not k.startswith("fov_head.")}
        model.load_state_dict(pose_state)
        from train_pose_only import MatchedCylinderDataset, collate_pairs

        dataset = MatchedCylinderDataset(
            Path(args.data_dir) / args.split,
            model_cfg["fov_degrees"],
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
        if "pose_head.token_mlp.0.weight" not in state:
            parser.error("Checkpoint is neither pose_only nor a joint pose model")
        scale = state["pose_head.input_scale"]
        pose_depth = len({
            key.split(".")[3]
            for key in state if key.startswith("pose_head.blocks.layers.")
        })
        model = PairImageCylinderModel(
            img_size=cfg.get("img_size", 128),
            patch_size=tuple(cfg.get("patch_size", (16, 4))),
            in_chans=3,
            embed_dim=cfg.get("embed_dim", 192),
            depth=cfg.get("depth", 4),
            num_heads=cfg.get("num_heads", 4),
            num_bins=cfg.get("num_bins", 128),
            dropout=cfg.get("dropout", 0.1),
            pose_embed_dim=state["pose_head.token_mlp.0.weight"].shape[0],
            pose_num_heads=cfg.get("pose_num_heads", 4),
            pose_depth=pose_depth,
            pose_dropout=cfg.get("pose_dropout", 0.1),
            fov_degrees=math.degrees(float(scale[0])) * 2,
            radius_scale=float(scale[1]),
            distance_scale=float(scale[2]),
        )
        model.load_full_state_dict_compatible(state)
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

    model.to(device).eval()
    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint.get("epoch"), "Stage:", checkpoint.get("training_stage"))
    print("Dataset:", Path(args.data_dir) / args.split)
    if pose_only:
        print("Matching: GT cylinder IDs, same as pose_only training.")
        result = evaluate_pose(model, loader, device, predict_batch=predict_pose_only_batch)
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
