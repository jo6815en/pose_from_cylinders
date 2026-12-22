import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

from augmentations import build_eval_transform


def _read_scene_fov(pairs, poses_path, required=False):
    """Read the scene FOV stored on one pose record in a pose JSON list."""
    values = [float(pair["scene_fov_degrees"]) for pair in pairs
              if "scene_fov_degrees" in pair]
    if not values:
        if required:
            raise ValueError(f"No scene_fov_degrees found in {poses_path}")
        return None
    if any(not 0.0 < value < 180.0 for value in values):
        raise ValueError(f"Invalid scene FOV in {poses_path}: {values}")
    if any(abs(value - values[0]) > 1e-6 for value in values[1:]):
        raise ValueError(f"Conflicting scene FOV values in {poses_path}: {values}")
    return values[0]


def colmap_transform_to_pose_2d(T_ab):
    """Convert COLMAP A-to-B transforms to [forward, left, sin(yaw), cos(yaw)].

    Supports a single [4, 4] transform or a batch [B, 4, 4]. Translation is
    camera B's center expressed in camera A coordinates, not T_ab's translation
    column directly.
    """
    if T_ab.shape[-2:] != (4, 4):
        raise ValueError(f"Expected COLMAP transform ending in [4, 4], got {tuple(T_ab.shape)}")

    rotation = T_ab[..., :3, :3]
    camera_b_in_a = -(
        rotation.transpose(-1, -2) @ T_ab[..., :3, 3].unsqueeze(-1)
    ).squeeze(-1)

    return torch.stack(
        [
            camera_b_in_a[..., 2],
            -camera_b_in_a[..., 0],
            0.5 * (rotation[..., 0, 2] - rotation[..., 2, 0]),
            0.5 * (rotation[..., 0, 0] + rotation[..., 2, 2]),
        ],
        dim=-1,
    )


class ForestPairDataset(Dataset):
    """Image-pair dataset for forest sequences and their relative camera poses.

    Expected layout::

        dataset_dir/
            images/
            relative_poses.json  # or another file selected by poses_file

    Each pose JSON is a list of records with ``from_image``, ``to_image``, and
    either ``T_a_to_b`` or ``T_ab``. The returned transform maps points from
    camera A coordinates to camera B coordinates.
    """

    def __init__(
        self,
        dataset_dir,
        transform=None,
        return_names=False,
        poses_file="relative_poses.json",
        return_fov=False,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.image_dir = self.dataset_dir / "images"
        self.return_names = return_names
        self.poses_file = poses_file

        poses_path = self.dataset_dir / poses_file
        with poses_path.open("r", encoding="utf-8") as file:
            self.pairs = json.load(file)

        if not isinstance(self.pairs, list):
            raise ValueError(f"Expected a list of image pairs in {poses_path}")
        self.return_fov = return_fov
        self.fov_degrees = _read_scene_fov(self.pairs, poses_path, required=return_fov)

        self.transform = transform or transforms.ToTensor()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        image_a_name = item.get("from_image", item.get("image_a"))
        image_b_name = item.get("to_image", item.get("image_b"))
        if image_a_name is None or image_b_name is None:
            raise KeyError(
                "Pose item must contain 'from_image'/'to_image' or 'image_a'/'image_b'"
            )

        image_a_path = self.image_dir / image_a_name
        image_b_path = self.image_dir / image_b_name
        with Image.open(image_a_path) as image:
            image_a = self.transform(image.convert("RGB"))
        with Image.open(image_b_path) as image:
            image_b = self.transform(image.convert("RGB"))

        if "T_a_to_b" in item:
            pose = item["T_a_to_b"]
        elif "T_ab" in item:
            pose = item["T_ab"]
        else:
            raise KeyError("Pose item must contain 'T_a_to_b' or 'T_ab'")

        T_ab = torch.tensor(pose, dtype=torch.float32)
        if T_ab.shape != (4, 4):
            raise ValueError(
                f"Relative pose for pair {idx} must have shape [4, 4], "
                f"got {tuple(T_ab.shape)}"
            )

        if self.return_names:
            result = {
                "image_a": image_a,
                "image_b": image_b,
                "T_ab": T_ab,
                "image_a_name": image_a_name,
                "image_b_name": image_b_name,
            }
            if self.return_fov:
                result["fov_degrees"] = torch.tensor(self.fov_degrees, dtype=torch.float32)
            return result
        result = (image_a, image_b, T_ab)
        if self.return_fov:
            return (*result, torch.tensor(self.fov_degrees, dtype=torch.float32))
        return result


class ForestConsistencyDataset(Dataset):
    """Unlabeled forest images with two independent photometric views."""

    def __init__(self, dataset_dir, image_size, stride=1):
        self.root = Path(dataset_dir)
        self.image_dir = self.root / "images"
        poses_file = self.root / f"relative_poses_stride_{stride}.json"
        with open(poses_file, "r", encoding="utf-8") as f:
            pairs = json.load(f)
        self.fov_degrees = _read_scene_fov(pairs, poses_file)
        # Each pair contributes its two images. Duplicates are harmless and
        # retain the complete image set used by the pair dataset.
        self.image_names = [name for pair in pairs for name in
                            (pair["from_image"], pair["to_image"])]
        self.base_transform = build_eval_transform(image_size)
        self.photo = transforms.ColorJitter(
            brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04
        )
        self.gray = transforms.RandomGrayscale(p=0.08)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        path = self.image_dir / self.image_names[idx]
        with Image.open(path) as im:
            image = im.convert("RGB")
        # ColorJitter/Grayscale alter appearance only; the same deterministic
        # resize/crop/normalization is applied to both views.
        view_a = self.base_transform(self.gray(self.photo(image.copy())))
        view_b = self.base_transform(self.gray(self.photo(image.copy())))
        return view_a, view_b
