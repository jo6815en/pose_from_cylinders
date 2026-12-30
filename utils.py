from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle


def move_batch_to_device(batch, device):
    """Move every tensor in a collated batch to the requested device."""
    return tuple(x.to(device, non_blocking=True) for x in batch)


def save_checkpoint(path, model, optimizer, history, epoch, val_metrics):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_metrics": val_metrics,
        "history": history,
    }, path)


@dataclass
class LoadedInferenceModel:
    """Model and checkpoint metadata returned by :func:`load_inference_model`."""

    model: torch.nn.Module
    model_kwargs: dict
    checkpoint: dict
    training_args: dict
    is_vision_checkpoint: bool
    is_pose_only_checkpoint: bool
    has_trained_pose: bool
    has_vision_model: bool


def load_inference_model(checkpoint_path, device, reload_model=False):
    """Load a pose-only, vision-pretrained, or joint model checkpoint.

    ``reload_model`` is useful in notebooks after editing ``model.py``. Normal
    scripts should leave it false so existing model imports keep their class
    identity.
    """
    import importlib
    import model as model_module

    if reload_model:
        model_module = importlib.reload(model_module)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training_args = checkpoint.get("args", {})
    state = checkpoint["model_state_dict"]
    training_stage = checkpoint.get("training_stage", "")
    is_vision_checkpoint = training_stage.startswith("vision_")
    is_pose_only_checkpoint = (
        "token_mlp.0.weight" in state
        and "pose_head.token_mlp.0.weight" not in state
    )
    has_trained_pose = is_pose_only_checkpoint or (
        not is_vision_checkpoint and "pose_head.token_mlp.0.weight" in state
    )
    has_vision_model = not is_pose_only_checkpoint

    if is_pose_only_checkpoint:
        model_kwargs = checkpoint["model_config"]
        model = model_module.MatchedPairPoseModel(**model_kwargs)
        pose_state = {
            key: value for key, value in state.items()
            if not key.startswith("fov_head.")
        }
        model.load_state_dict(pose_state)
    else:
        model_kwargs = dict(
            img_size=training_args.get("img_size", 128),
            patch_size=tuple(training_args.get("patch_size", (16, 4))),
            in_chans=3,
            embed_dim=training_args.get("embed_dim", 192),
            depth=training_args.get("depth", 4),
            num_heads=training_args.get("num_heads", 4),
            num_bins=training_args.get("num_bins", 128),
            dropout=training_args.get("dropout", 0.1),
            fov_degrees=training_args.get("fov_degrees", 90.0),
        )
        if has_trained_pose:
            scale = state["pose_head.input_scale"]
            model_kwargs.update(
                pose_embed_dim=state["pose_head.token_mlp.0.weight"].shape[0],
                pose_num_heads=training_args.get("pose_num_heads", 4),
                pose_depth=len({
                    key.split(".")[3] for key in state
                    if key.startswith("pose_head.blocks.layers.")
                }),
                pose_dropout=training_args.get("pose_dropout", 0.1),
                fov_degrees=float(scale[0]) * 360 / np.pi,
                radius_scale=float(scale[1]),
                distance_scale=float(scale[2]),
            )
        model = model_module.PairImageCylinderModel(**model_kwargs)
        if is_vision_checkpoint:
            vision_prefixes = (
                "backbone.", "vision_head.", "corr_decoder.", "image_fov_head."
            )
            vision_state = {
                key: value for key, value in state.items()
                if key.startswith(vision_prefixes)
            }
            expected = {
                key for key in model.state_dict()
                if key.startswith(vision_prefixes)
            }
            allowed_missing = {
                key for key in expected if key.startswith("image_fov_head.")
            }
            if (
                set(vision_state) - expected
                or expected - set(vision_state) - allowed_missing
            ):
                raise ValueError(
                    "Vision checkpoint does not match the model's vision modules."
                )
            model.load_state_dict(vision_state, strict=False)
        else:
            model.load_full_state_dict_compatible(state)

    model = model.to(device).eval()
    return LoadedInferenceModel(
        model=model,
        model_kwargs=model_kwargs,
        checkpoint=checkpoint,
        training_args=training_args,
        is_vision_checkpoint=is_vision_checkpoint,
        is_pose_only_checkpoint=is_pose_only_checkpoint,
        has_trained_pose=has_trained_pose,
        has_vision_model=has_vision_model,
    )


def predict_pose_batch(
    model,
    batch,
    device,
    model_input_indices=(0, 1),
    target_index=2,
    sample_indices_index=4,
):
    """Adapt a tuple batch to ``metrics.evaluate_pose``'s custom predictor.

    The selected batch entries are passed to ``model`` as positional inputs.
    By default this supports ``MatchedCylinderDataset`` batches shaped as
    ``(pairs, valid, target, fov, original_indices)``.
    """
    model_inputs = [
        batch[index].to(device, non_blocking=True)
        for index in model_input_indices
    ]
    prediction = model(*model_inputs)
    return prediction, batch[target_index], batch[sample_indices_index]

def pose_to_xy_yaw(pose):
    """
    pose: Tensor med shape (4,) = [tx, ty, sin(yaw), cos(yaw)]
    """
    pose = pose.detach().cpu()
    tx, ty, s, c = pose.tolist()
    yaw = np.arctan2(s, c)
    return tx, ty, yaw

def plot_relative_pose(gt_pose, pred_pose, dataset_name=None):
    gt_tx, gt_ty, gt_yaw = pose_to_xy_yaw(gt_pose)
    pr_tx, pr_ty, pr_yaw = pose_to_xy_yaw(pred_pose)

    gt_translation_norm = np.hypot(gt_tx, gt_ty)
    pred_translation_norm = np.hypot(pr_tx, pr_ty)
    if gt_translation_norm > 1e-8 and pred_translation_norm > 1e-8:
        scale = gt_translation_norm / pred_translation_norm
        pr_tx *= scale
        pr_ty *= scale

    fig, ax = plt.subplots(figsize=(6, 6))

    # Camera A som origin
    ax.scatter(0.0, 0.0, c="black", s=60, label="Camera A")
    ax.annotate("A", (0.0, 0.0), xytext=(6, 6), textcoords="offset points")

    arrow_len = 0.5

    # GT
    ax.scatter(gt_tx, gt_ty, c="green", s=70, label="GT B")
    ax.quiver(
        gt_tx, gt_ty,
        arrow_len * np.cos(gt_yaw),
        arrow_len * np.sin(gt_yaw),
        angles="xy", scale_units="xy", scale=1,
        color="green", width=0.006
    )
    ax.annotate("GT B", (gt_tx, gt_ty), xytext=(6, 6), textcoords="offset points", color="green")

    # Prediction
    ax.scatter(pr_tx, pr_ty, c="red", s=70, label="Pred B")

    ax.quiver(
        pr_tx, pr_ty,
        arrow_len * np.cos(pr_yaw), 
        arrow_len * np.sin(pr_yaw),
        angles="xy", scale_units="xy", scale=1,
        color="red", width=0.006
    )
    ax.annotate("Pred B", (pr_tx, pr_ty), xytext=(6, 6), textcoords="offset points", color="red")

    xs = [0.0, gt_tx, pr_tx]
    ys = [0.0, gt_ty, pr_ty]
    pad = 0.5
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    title = "Relative pose: GT vs prediction (prediction scaled to GT distance)"
    if dataset_name:
        title += f" ({dataset_name})"
    ax.set_title(title)
    ax.legend()
    plt.show()


def pose_to_text(pose_4):
    """
    pose_4: tensor [tx, ty, sin(yaw), cos(yaw)]
    """
    tx, ty, s, c = pose_4.tolist()
    yaw_deg = np.degrees(np.arctan2(s, c))
    return f"tx={tx:.3f}, ty={ty:.3f}, yaw={yaw_deg:.1f}°"

def show_image_pair(img_a, img_b, title=None):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(img_a.permute(1, 2, 0).cpu().clamp(0, 1))
    axes[0].set_title("Image A")
    axes[0].axis("off")

    axes[1].imshow(img_b.permute(1, 2, 0).cpu().clamp(0, 1))
    axes[1].set_title("Image B")
    axes[1].axis("off")

    if title is not None:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def _as_numpy_image(img):
    if hasattr(img, "detach"):
        img = img.detach().cpu()

    if hasattr(img, "permute") and img.dim() == 3 and img.shape[0] in (1, 3, 4):
        img = img.permute(1, 2, 0)

    img = np.asarray(img)

    if img.ndim == 2:
        return np.clip(img, 0.0, 1.0)

    if img.shape[-1] == 1:
        img = img[..., 0]

    return np.clip(img, 0.0, 1.0)


def _as_numpy_vision(vision):
    if hasattr(vision, "detach"):
        vision = vision.detach().cpu()
    return np.asarray(vision, dtype=float)


def _selected_cylinder_bins(vision, occ_threshold, group_adjacent, max_cylinders):
    occ = vision[:, 0]
    active = np.flatnonzero(occ > occ_threshold)

    if active.size == 0:
        return active

    if group_adjacent:
        breaks = np.where(np.diff(active) > 1)[0] + 1
        groups = np.split(active, breaks)
        active = np.array([group[np.argmax(occ[group])] for group in groups], dtype=int)

    if max_cylinders is not None and active.size > max_cylinders:
        strongest = np.argsort(occ[active])[-max_cylinders:]
        active = active[strongest]

    return np.sort(active)


def _cylinder_span_pixels(
    bin_idx,
    radius,
    depth,
    num_bins,
    image_width,
    fov_degrees,
    min_width_px,
    flip_x=True,
):
    if depth <= 0.0:
        return None

    fov = np.deg2rad(fov_degrees)
    theta = np.linspace(-0.5 * fov, 0.5 * fov, num_bins)[bin_idx]
    focal_px = image_width / (2.0 * np.tan(0.5 * fov))

    rel_radius = np.clip(radius / max(depth, 1e-6), 0.0, 0.98)
    half_angle = np.arcsin(rel_radius)

    image_sign = -1.0 if flip_x else 1.0
    x_center = image_width / 2.0 + image_sign * focal_px * np.tan(theta)
    x_left = image_width / 2.0 + image_sign * focal_px * np.tan(theta - half_angle)
    x_right = image_width / 2.0 + image_sign * focal_px * np.tan(theta + half_angle)

    if x_left > x_right:
        x_left, x_right = x_right, x_left

    if x_right - x_left < min_width_px:
        half_width = 0.5 * min_width_px
        x_left = x_center - half_width
        x_right = x_center + half_width

    x_left = np.clip(x_left, 0.0, image_width - 1.0)
    x_right = np.clip(x_right, 0.0, image_width - 1.0)
    x_center = np.clip(x_center, 0.0, image_width - 1.0)

    return x_left, x_center, x_right


def plot_estimated_cylinders_on_images(
    images,
    visions,
    titles=None,
    occ_threshold=0.4,
    fov_degrees=90.0,
    flip_x=False,
    color="tab:orange",
    alpha=0.22,
    line_width=1.8,
    min_width_px=2.0,
    group_adjacent=True,
    max_cylinders=None,
    figsize=None,
):
    """
    Plotta estimerade cylindrar från vision-output ovanpå en eller flera bilder.

    images: en bild (C,H,W) eller lista med bilder.
    visions: motsvarande vision tensor/array med shape (N,3) eller (N,4):
        [occupancy, radius, depth, optional_id].
    flip_x: True om bin-indexeringen är spegelvänd så att bin 0 ligger till höger.
             Modellens standardindexering har bin 0 till vänster.
    """
    if not isinstance(images, (list, tuple)):
        images = [images]
        visions = [visions]

    if isinstance(fov_degrees, (list, tuple, np.ndarray, torch.Tensor)):
        if torch.is_tensor(fov_degrees):
            fov_degrees = fov_degrees.detach().cpu().numpy()
        fovs = np.asarray(fov_degrees, dtype=float).reshape(-1).tolist()
        if len(fovs) == 1:
            fovs *= len(images)
    else:
        fovs = [float(fov_degrees)] * len(images)
    if len(fovs) != len(images):
        raise ValueError("fov_degrees must be a scalar or contain one value per image")

    if titles is None:
        titles = [None] * len(images)

    if len(images) != len(visions):
        raise ValueError("images och visions måste ha samma längd")

    if len(titles) != len(images):
        raise ValueError("titles måste vara None eller ha samma längd som images")

    if figsize is None:
        figsize = (5 * len(images), 4)

    fig, axes = plt.subplots(1, len(images), figsize=figsize, squeeze=False)
    axes = axes[0]

    for ax, img, vision, title, fov_i in zip(axes, images, visions, titles, fovs):
        img_np = _as_numpy_image(img)
        vision_np = _as_numpy_vision(vision)

        if vision_np.ndim != 2 or vision_np.shape[1] < 3:
            raise ValueError("vision måste ha shape (N,3) eller (N,4)")

        height, width = img_np.shape[:2]
        ax.imshow(img_np)

        active_bins = _selected_cylinder_bins(
            vision_np,
            occ_threshold=occ_threshold,
            group_adjacent=group_adjacent,
            max_cylinders=max_cylinders,
        )

        for bin_idx in active_bins:
            occ, radius, depth = vision_np[bin_idx, :3]
            span = _cylinder_span_pixels(
                bin_idx=bin_idx,
                radius=radius,
                depth=depth,
                num_bins=vision_np.shape[0],
                image_width=width,
                fov_degrees=fov_i,
                min_width_px=min_width_px,
                flip_x=flip_x,
            )

            if span is None:
                continue

            x_left, x_center, x_right = span
            rect_width = max(x_right - x_left, min_width_px)

            ax.add_patch(
                Rectangle(
                    (x_left, 0.0),
                    rect_width,
                    height - 1.0,
                    facecolor=color,
                    edgecolor="none",
                    alpha=alpha,
                )
            )
            ax.add_patch(
                Rectangle(
                    (x_left, 0.0),
                    rect_width,
                    height - 1.0,
                    facecolor="none",
                    edgecolor=color,
                    linewidth=line_width,
                    alpha=0.95,
                )
            )
            ax.axvline(x_center, color=color, linewidth=1.0, alpha=0.9)
            ax.text(
                x_center,
                2.0,
                f"{occ:.2f}",
                color=color,
                fontsize=8,
                ha="center",
                va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 1.5},
            )

        if title is not None:
            ax.set_title(title)

        ax.set_xlim(0, width - 1)
        ax.set_ylim(height - 1, 0)
        ax.axis("off")

    fig.tight_layout()
    plt.show()

    return fig, axes


def build_inference_loaders(
    test_dataset,
    training_args,
    img_size,
    batch_size,
    is_pose_only_checkpoint,
    pose_model_kwargs,
    vision_on_gt_pose_subset=False,
):
    """Build the inference notebook's test loaders for vision and pose."""
    from torch.utils.data import DataLoader, Subset
    from dataset import SceneTwoPairsDataset
    from model import gt_bin_matches
    from train_pose_only import MatchedCylinderDataset, collate_pairs

    gt_occ_threshold = training_args.get("occ_thresh", 0.5)
    if is_pose_only_checkpoint:
        pose_dataset = MatchedCylinderDataset(
            test_dataset, pose_model_kwargs["fov_degrees"], gt_occ_threshold
        )
        infer_loader = DataLoader(
            pose_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_pairs,
        )
        print("Pose-only eligible test pairs:", len(pose_dataset))
        return infer_loader, None

    infer_dataset = SceneTwoPairsDataset(
        root_dir=str(test_dataset),
        image_size=training_args.get("img_size", img_size),
        return_two_pairs=False,
        random_pair=False,
        return_fov=True,
    )
    infer_loader = DataLoader(
        infer_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    pose_subset_indices = []
    for sample_index, sample in enumerate(infer_dataset.samples):
        record_a, record_b = sample.images[:2]
        gt_a = torch.as_tensor(record_a["vision"], dtype=torch.float32)
        gt_b = torch.as_tensor(record_b["vision"], dtype=torch.float32)
        matches = gt_bin_matches(
            gt_a.unsqueeze(0), gt_b.unsqueeze(0), gt_occ_threshold
        )[0]
        if len(matches) < 2:
            continue
        pose = infer_dataset._relative_pose_2d(
            record_a["camera"], record_b["camera"]
        )
        if not torch.isfinite(pose).all():
            raise ValueError(f"Nonfinite GT pose in sample {sample_index}")
        if pose[:2].norm() > 1e-6:
            pose_subset_indices.append(sample_index)

    vision_loader = (
        DataLoader(
            Subset(infer_dataset, pose_subset_indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        if vision_on_gt_pose_subset else infer_loader
    )
    print("Inference dataset size:", len(infer_dataset))
    print("GT-eligible pose pairs:", len(pose_subset_indices))
    print(
        "Vision evaluated on:",
        "GT pose subset" if vision_on_gt_pose_subset else "all pairs",
    )
    return infer_loader, vision_loader


def visualize_forest_pair(
    model,
    dataset_dir,
    stride,
    sample_idx,
    image_size,
    device,
    occ_threshold,
    pose_threshold=None,
    show_pose=False,
    show_text=False,
):
    """Predict and plot cylinders for one forest pair, optionally comparing pose."""
    from torchvision import transforms
    from forest_dataset import ForestPairDataset, colmap_transform_to_pose_2d

    dataset = ForestPairDataset(
        dataset_dir=dataset_dir,
        poses_file=f"relative_poses_stride_{stride}.json",
        transform=transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]),
        return_names=True,
    )
    if not 0 <= sample_idx < len(dataset):
        raise IndexError("sample_idx is outside the selected forest dataset")

    sample = dataset[sample_idx]
    image_a = sample["image_a"].unsqueeze(0).to(device)
    image_b = sample["image_b"].unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        vision_a, vision_b, _ = model(
            image_a, image_b, compute_pose=False, return_corr=False,
        )

    plot_estimated_cylinders_on_images(
        [image_a[0], image_b[0]],
        [vision_a[0], vision_b[0]],
        titles=[f"A: {sample['image_a_name']}", f"B: {sample['image_b_name']}"],
        occ_threshold=occ_threshold,
        flip_x=False,
    )
    title = (
        f"Snoge stride {stride}, pair {sample_idx}: "
        f"{sample['image_a_name']} → {sample['image_b_name']}"
    )
    show_image_pair(image_a[0], image_b[0], title=title)

    result = {"sample": sample, "vision_a": vision_a[0], "vision_b": vision_b[0]}
    if show_pose:
        if pose_threshold is None:
            pose_threshold = occ_threshold
        gt_pose = colmap_transform_to_pose_2d(sample["T_ab"])
        with torch.inference_mode():
            pred_pose, pose_valid = model.predict_pose_from_images(
                image_a, image_b, pred_occ_thresh=pose_threshold,
            )
        pose_valid = bool(pose_valid[0]) and gt_pose[:2].norm() > 1e-6
        result["pose_valid"] = pose_valid
        if pose_valid:
            pred_pose = pred_pose[0].detach().cpu()
            result.update(gt_pose=gt_pose, pred_pose=pred_pose)
            if show_text:
                print("Snoge GT pose:", pose_to_text(gt_pose))
                print("Snoge predicted pose:", pose_to_text(pred_pose))
            plot_relative_pose(gt_pose, pred_pose, dataset_name=f"Snoge stride {stride}")
        else:
            print("Pose unavailable for the selected Snoge pair.")
    return result
