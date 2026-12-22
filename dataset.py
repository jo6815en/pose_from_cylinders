from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass(frozen=True)
class _Sample:
    scene_dir: Path
    images: List[Dict[str, Any]]
    cylinders: List[Dict[str, Any]]
    fov_degrees: float


class SceneTwoPairsDataset(Dataset):
    """Draw two distinct labeled images from each cylinder scene on access.

    Default:
        Returns one pair per item:
            img_a, vision_a, img_b, vision_b, pose_ab

    Optional:
        If return_two_pairs=True, returns two pairs from the same scene.
    """

    def __init__(
        self,
        root_dir: str | Path = "dataset",
        image_size: int = 128,
        debug: bool = False,
        shuffle_pairs: bool = False,
        return_two_pairs: bool = False,
        transform=None,
        return_fov: bool = False,
        random_pair: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.debug = debug
        self.shuffle_pairs = shuffle_pairs
        self.return_two_pairs = return_two_pairs
        self.return_fov = return_fov
        self.random_pair = random_pair

        if transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((image_size, image_size)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transform

        self.samples: List[_Sample] = []
        scene_diagnostics = []
        for scene_dir in sorted(self.root_dir.glob("scene_*")):
            label_file = scene_dir / "labels.json"
            if not label_file.exists():
                scene_diagnostics.append(f"{scene_dir.name}: labels.json saknas")
                continue

            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            cylinders = data.get("cylinders", [])
            fov = float(data["settings"]["scene_fov_degrees"])

            # New format: one record per image. Accept common names for the
            # image path and scene-level parallel arrays as well.
            records = data.get("images")
            if isinstance(records, list) and records and isinstance(records[0], dict):
                images = [dict(record) for record in records]
            else:
                names = records if isinstance(records, list) else data.get("image_paths", [])
                visions = data.get("visions", [])
                cameras = data.get("cameras", [])
                images = []
                for i, name in enumerate(names):
                    images.append({
                        "image": name,
                        "vision": visions[i] if i < len(visions) else None,
                        "camera": cameras[i] if i < len(cameras) else None,
                    })

            # Retain compatibility with the earlier pair-based annotation by
            # flattening its endpoints into the same per-image representation.
            if not images:
                by_name = {}
                for pair in data.get("pairs", []):
                    if not isinstance(pair, dict):
                        continue
                    for n, v, c in (("image1", "vision1", "camera1"),
                                    ("image2", "vision2", "camera2")):
                        if n in pair:
                            by_name[pair[n]] = {
                                "image": pair[n], "vision": pair.get(v),
                                "camera": pair.get(c, data.get(c)),
                            }
                images = list(by_name.values())

            if not 0.0 < fov < 180.0:
                raise ValueError(f"Invalid horizontal FOV {fov} in scene {scene_dir}")

            record_count = len(images)
            first_record_keys = sorted(images[0]) if images and isinstance(images[0], dict) else []
            images = [im for im in images if self._record_has_fields(im)]
            if len(images) >= 2:
                self.samples.append(_Sample(scene_dir, images, cylinders, fov))
            else:
                scene_diagnostics.append(
                    f"{scene_dir.name}: bildposter={record_count}, giltiga={len(images)}, "
                    f"första postens fält={first_record_keys}"
                )

        if not self.samples:
            details = "; ".join(scene_diagnostics[:5]) or "inga scene_*-kataloger hittades"
            raise ValueError(
                f"Inga scener med minst två giltiga bilder hittades i {self.root_dir}. "
                f"Scenexempel: {details}"
            )

        if self.shuffle_pairs:
            random.shuffle(self.samples)

    @staticmethod
    def _record_has_fields(record: Dict[str, Any]) -> bool:
        return (any(k in record for k in ("image", "path", "filename", "image_path"))
                and "vision" in record and "camera" in record)

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve_path(self, scene_dir: Path, maybe_path: Any) -> Path:
        path = Path(maybe_path)

        candidate = scene_dir / path
        if candidate.exists():
            return candidate

        if path.is_absolute() and path.exists():
            return path

        parts = path.parts
        for i, part in enumerate(parts):
            if part.startswith("scene_"):
                stripped = Path(*parts[i + 1 :])
                candidate = scene_dir / stripped
                if candidate.exists():
                    return candidate

        raise FileNotFoundError(
            f"Kunde inte hitta filen för path={maybe_path}. "
            f"Försökte relativt till scene_dir={scene_dir}."
        )

    def _load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img)

    def _load_vision(self, vision: Any) -> torch.Tensor:
        return torch.as_tensor(vision, dtype=torch.float32)

    def _load_cylinders(self, cylinders: Any) -> torch.Tensor:
        return torch.as_tensor(
            [[c["x"], c["y"], c["r"], c["h"]] for c in cylinders],
            dtype=torch.float32,
        )

    def _camera_to_matrix(self, camera: Dict[str, Any]) -> torch.Tensor:
        if "R" not in camera or "t" not in camera:
            raise KeyError('camera måste innehålla nycklarna "R" och "t"')

        R = torch.as_tensor(camera["R"], dtype=torch.float32)
        t = torch.as_tensor(camera["t"], dtype=torch.float32).reshape(3)

        if R.shape != (3, 3):
            raise ValueError(f"Förväntade R med shape (3, 3), fick {tuple(R.shape)}")

        T = torch.eye(4, dtype=torch.float32)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    def _rotation_matrix_to_quaternion(self, R: torch.Tensor) -> torch.Tensor:
        trace = R[0, 0] + R[1, 1] + R[2, 2]

        if trace > 0.0:
            s = torch.sqrt(trace + 1.0) * 2.0
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            s = torch.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / s
            qx = 0.25 * s
            qy = (R[0, 1] + R[1, 0]) / s
            qz = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = torch.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / s
            qx = (R[0, 1] + R[1, 0]) / s
            qy = 0.25 * s
            qz = (R[1, 2] + R[2, 1]) / s
        else:
            s = torch.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / s
            qx = (R[0, 2] + R[2, 0]) / s
            qy = (R[1, 2] + R[2, 1]) / s
            qz = 0.25 * s

        q = torch.stack([qw, qx, qy, qz])
        q = q / (torch.linalg.norm(q) + 1e-8)

        if q[0] < 0:
            q = -q
        return q

    def _relative_pose_2d(
        self,
        camera1: Dict[str, Any],
        camera2: Dict[str, Any],
    ) -> torch.Tensor:

        # Camera positions are already stored in the
        # normalized cam1/world frame.
        p1 = torch.as_tensor(
            camera1["position"],
            dtype=torch.float32,
        )

        p2 = torch.as_tensor(
            camera2["position"],
            dtype=torch.float32,
        )

        # Cam2 position relative to Cam1
        t_xy = p2[:2] - p1[:2]

        # Extract camera forward directions from world->camera R.
        R1 = torch.as_tensor(camera1["R"], dtype=torch.float32)
        R2 = torch.as_tensor(camera2["R"], dtype=torch.float32)

        f1 = R1.T[:, 1]
        f2 = R2.T[:, 1]

        yaw1 = torch.atan2(f1[1], f1[0])
        yaw2 = torch.atan2(f2[1], f2[0])

        yaw = yaw2 - yaw1
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))

        return torch.stack([
            t_xy[0],
            t_xy[1],
            torch.sin(yaw),
            torch.cos(yaw),
        ])

    @staticmethod
    def _image_path(record: Dict[str, Any]) -> Any:
        for key in ("image", "path", "filename", "image_path"):
            if key in record:
                return record[key]
        raise KeyError("Bildpost saknar image/path/filename/image_path")

    def _get_pair(self, idx: int):
        sample = self.samples[idx]
        scene_dir = sample.scene_dir
        record_a, record_b = (
            random.sample(sample.images, 2) if self.random_pair else sample.images[:2]
        )
        path_a = self._resolve_path(scene_dir, self._image_path(record_a))
        path_b = self._resolve_path(scene_dir, self._image_path(record_b))

        img_a = self._load_image(path_a)
        img_b = self._load_image(path_b)
        vision_a = self._load_vision(record_a["vision"])
        vision_b = self._load_vision(record_b["vision"])
        camera1, camera2 = record_a["camera"], record_b["camera"]

        pose_ab = self._relative_pose_2d(camera1, camera2)

        result = (
            (img_a, vision_a, img_b, pose_ab, str(path_a), str(path_b), camera1, camera2)
            if self.debug else (img_a, vision_a, img_b, vision_b, pose_ab)
        )
        if self.return_fov:
            return (*result, torch.tensor(sample.fov_degrees, dtype=torch.float32))
        return result

    def __getitem__(self, idx: int):
        if not self.return_two_pairs:
            return self._get_pair(idx)

        pair1 = self._get_pair(idx)
        pair2 = self._get_pair(idx)

        if self.debug:
            return pair1, pair2

        return (*pair1, *pair2)
