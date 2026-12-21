# Pose from Cylinders

This repository trains an image-pair model that uses cylinders in a scene as geometric anchors. Given two images, the model predicts both:

- a `vision` representation for each image: `[occupancy, radius, depth]` per horizontal bin
- a relative 2D pose between the images: `[tx, ty, sin(yaw), cos(yaw)]`

Training is organized as scripts: `train_vision.py` pretrains the vision model, `train_pose_only.py` pretrains the pose head, and `train_tot.py` combines and fine-tunes them. `train_all_from_start.py` is an alternate joint-training route from scratch.

## Repository Overview

- `train_vision.py`: occupancy and geometry vision pretraining.
- `train_pose_only.py`: standalone pose-head pretraining.
- `train_tot.py`: staged adaptation and joint fine-tuning.
- `train_all_from_start.py`: joint training from scratch.
- `analyze_dataset.ipynb`: dataset and camera-pose analysis/debugging.
- `model.py`: pair model with patch embedding, Transformer backbone, vision head, and pose head.
- `dataset.py`: dataset class for synthetic cylinder scenes with `labels.json` annotations.
- `forest_dataset.py`: dataset classes for forest image pairs and unlabeled forest consistency views.
- `losses.py`: supervised loss, pose loss, vision loss, Sinkhorn matching, radius consistency, and reprojection loss.
- `utils.py`: plotting utilities and small pose/vision helper functions.
- `debugger.py`: helpers for inspecting cameras, yaw, and dataset entries.
- `ex_train_loop.py`: minimal example for reading `ForestPairDataset`.
- `working_requirements.txt`: dependencies used in the working environment.

## Data

The data directories are ignored by git and are expected to exist locally in the repository root.

### Synthetic Cylinder Data

`SceneTwoPairsDataset` reads directories with this structure:

```text
dataset/
  scene_000/
    labels.json
    images/
      pair_000_cam1.png
      pair_000_cam2.png
      ...
```

The same format is used for directories such as:

```text
dataset/
valdataset/
testdataset/
```

Each `labels.json` can use the scene-based format (recommended):

```json
{
  "fov_degrees": 90,
  "images": [
    {"image": "images/view_000.png", "vision": [], "camera": {"position": [], "R": []}},
    {"image": "images/view_001.png", "vision": [], "camera": {"position": [], "R": []}}
  ]
}
```

The dataset has one item per scene and randomly selects two distinct entries
from `images` each time an item is read. Each image entry contains:

- `image` (also accepts `path`, `filename`, or `image_path`)
- `vision`
- `camera` with `position` and `R`

`fov_degrees` is stored per scene. Pass `return_fov=True` to
`SceneTwoPairsDataset` to append it to each returned sample. Training scripts
use an image-level FOV estimate in degrees and a normalized squared FOV regression
loss. `PairImageCylinderModel(..., return_pose_inputs=True)` exposes it as
`pose_info["estimated_fov_degrees"]`; `predict_pose_and_fov_from_images()` returns
the predicted pose, predicted FOV, and pose-valid mask together.
During supervised training, the scene FOV is used for decoder alignment,
matching, and reprojection geometry. At inference, the FOV head estimates it
before those geometric steps, so different scene FOVs are handled per sample.
The older `pairs` format remains supported; its endpoints are flattened into
scene images. Set `random_pair=False` for repeatable evaluation pairs.

For legacy datasets, each `labels.json` can instead contain a `pairs` list
where each pair has:

- `image1`, `image2`
- `vision1`, `vision2`
- `camera1`, `camera2`, either on the pair object or at scene level

The labeled `vision` array has shape `(num_bins, 4)`:

```text
[occupancy, radius, depth, cylinder_id]
```

The model predicts the corresponding `(num_bins, 3)` representation:

```text
[occupancy, radius, depth]
```

### Forest/COLMAP Data

`ForestPairDataset` reads:

```text
forestdataset/
  images/
    ...
  relative_poses.json
```

Each entry in `relative_poses.json` should contain:

- `from_image`
- `to_image`
- `T_ab`, a relative 4x4 transform from camera/frame A to B

## Installation

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r working_requirements.txt
```

Run a training script with its command-line options, or open the corresponding notebook for an interactive workflow:

```bash
jupyter notebook
```

If `jupyter` is not available in the environment, install it separately:

```bash
pip install notebook
```

## Training

The staged workflow is:

1. Run `train_vision.py --stage occupancy`.
2. Run `train_vision.py --stage geometry --init-checkpoint PATH` with the occupancy checkpoint.
3. Run `train_pose_only.py` to train the pose head from matched GT cylinders.
4. Run `train_tot.py --vision-checkpoint PATH --pose-checkpoint PATH` to adapt and jointly fine-tune.

Use `train_all_from_start.py` when training the full image-pair model jointly from scratch. The `run_vision_occupancy.slurm`, `run_vision_geometry.slurm`, and `run_train_all_from_start.slurm` files provide cluster launch examples.

The main loss terms are:

- supervised vision loss against synthetic labels
- supervised relative pose loss
- matched radius consistency between views
- matched 2D reprojection loss between views
- additional forest/COLMAP consistency after a start epoch

## Visualization

`utils.py` provides:

```python
plot_estimated_cylinders_on_images(images, visions, occ_threshold=0.6, flip_x=True)
```

It draws predicted cylinders as vertical overlay bands on top of the images. `flip_x=True` is used because the vision-bin direction is mirrored relative to the image x-coordinate.

The training notebooks include cells for:

- plotting ground-truth vs predicted `occupancy`, `radius`, and `depth`
- plotting predicted cylinders on synthetic test images
- plotting predicted cylinders on a sample from `forest_loader`
- plotting relative pose with `plot_relative_pose`

## Quick Checks

Check that the Python files compile:

```bash
venv/bin/python -m py_compile model.py dataset.py forest_dataset.py losses.py utils.py debugger.py
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.

## Notes

- Data directories are not versioned according to `.gitignore`.
- The forest data has no cylinder ground truth; it uses model predictions and geometric consistency between views.
