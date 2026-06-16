import argparse
import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms


SEED = 42
IMAGE_SIZE = 224
DATA_ROOT = Path("data/sequences")
SPLIT_ROOT = Path("data/splits")
CHECKPOINT_PATH = Path("checkpoint/best_tracking_regressor.pt")
OUTPUT_PATH = Path("outputs/hparam_search/tracking_hparam_results.csv")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_image_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def load_splits(split_root: Path) -> Tuple[List[str], List[str], List[str]]:
    def read_split(name: str) -> List[str]:
        path = split_root / f"{name}.txt"
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]

    return read_split("train"), read_split("val"), read_split("test")


def parse_bbox_line(line: str) -> List[float]:
    return [float(x) for x in line.replace(",", " ").split()]


def load_sequence_with_gt(sequence_path: Path) -> Tuple[List[Path], np.ndarray]:
    image_dir = sequence_path / "img"
    frame_paths = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    gt_path = sequence_path / "groundtruth_rect.txt"
    bboxes = np.array([parse_bbox_line(line) for line in gt_path.read_text().splitlines() if line.strip()], dtype=np.float32)
    if len(frame_paths) != len(bboxes):
        raise ValueError(f"Frame / GT length mismatch for {sequence_path.name}: {len(frame_paths)} vs {len(bboxes)}")
    return frame_paths, bboxes


def bbox_center(bbox: np.ndarray) -> Tuple[float, float]:
    x, y, w, h = bbox.astype(float)
    return x + w / 2, y + h / 2


def clip_bbox_to_image(bbox: np.ndarray, image_shape: Tuple[int, int, int]) -> np.ndarray:
    image_h, image_w = image_shape[:2]
    x, y, w, h = bbox.astype(float)
    x1 = np.clip(x, 0, image_w - 1)
    y1 = np.clip(y, 0, image_h - 1)
    x2 = np.clip(x + w, x1 + 1, image_w)
    y2 = np.clip(y + h, y1 + 1, image_h)
    return np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)


@dataclass
class CropInfo:
    x1: float
    y1: float
    crop_size: float
    output_size: int


def crop_search_region(
    image: np.ndarray,
    previous_bbox: np.ndarray,
    scale: float = 2.0,
    output_size: int = IMAGE_SIZE,
    pad_value: Tuple[int, int, int] = (128, 128, 128),
) -> Tuple[np.ndarray, CropInfo]:
    image_h, image_w = image.shape[:2]
    cx, cy = bbox_center(previous_bbox)
    crop_size = int(math.ceil(max(float(previous_bbox[2]), float(previous_bbox[3])) * scale))
    crop_size = max(crop_size, 2)

    x1 = int(round(cx - crop_size / 2))
    y1 = int(round(cy - crop_size / 2))
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(image_w, x2)
    src_y2 = min(image_h, y2)

    crop = np.full((crop_size, crop_size, 3), pad_value, dtype=image.dtype)

    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + max(0, src_x2 - src_x1)
    dst_y2 = dst_y1 + max(0, src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        crop[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]

    crop_resized = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return crop_resized, CropInfo(x1=x1, y1=y1, crop_size=crop_size, output_size=output_size)


def crop_to_frame_coordinates(normalized_bbox: np.ndarray, crop_info: CropInfo) -> np.ndarray:
    x, y, w, h = normalized_bbox.astype(float)
    scale = crop_info.crop_size
    return np.array(
        [
            crop_info.x1 + x * scale,
            crop_info.y1 + y * scale,
            w * scale,
            h * scale,
        ],
        dtype=np.float32,
    )


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax, ay, aw, ah = box_a.astype(float)
    bx, by, bw, bh = box_b.astype(float)

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def evaluate_sequence(predictions: np.ndarray, ground_truth: np.ndarray) -> Dict[str, float]:
    ious = np.array([compute_iou(p, g) for p, g in zip(predictions, ground_truth)], dtype=np.float32)
    pred_centers = np.array([bbox_center(p) for p in predictions], dtype=np.float32)
    gt_centers = np.array([bbox_center(g) for g in ground_truth], dtype=np.float32)
    center_errors = np.linalg.norm(pred_centers - gt_centers, axis=1)
    return {
        "mean_iou": float(ious.mean()),
        "success_rate_0.5": float((ious >= 0.5).mean()),
        "avg_center_error": float(center_errors.mean()),
        "failure_count": int((ious < 0.1).sum()),
    }


class TrackingRegressor(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = torchvision.models.resnet50(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 4)

    def forward(self, x):
        return torch.sigmoid(self.backbone(x))


def load_model(device: torch.device, checkpoint_path: Path) -> nn.Module:
    model = TrackingRegressor(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()
    return model


eval_transform = transforms.Compose(
    [
        transforms.ToPILImage(),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


@torch.no_grad()
def predict_bbox_in_crop(model: nn.Module, crop_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    crop_tensor = eval_transform(crop_rgb).unsqueeze(0).to(device)
    pred = model(crop_tensor).detach().cpu().numpy()[0]
    return np.clip(pred.astype(np.float32), 0.0, 1.0)


def stabilize_bbox_prediction(
    predicted_bbox: np.ndarray,
    previous_bbox: np.ndarray,
    initial_bbox: np.ndarray,
    image_shape: Tuple[int, int, int],
    size_alpha: float,
    min_size_scale: float,
    max_size_scale: float,
    initial_min_size_scale: float,
    aspect_ratio_limit: Optional[float],
) -> np.ndarray:
    px, py, pw, ph = predicted_bbox.astype(float)
    _, _, prw, prh = previous_bbox.astype(float)
    _, _, iw, ih = initial_bbox.astype(float)
    cx, cy = px + pw / 2, py + ph / 2

    sw = size_alpha * pw + (1 - size_alpha) * prw
    sh = size_alpha * ph + (1 - size_alpha) * prh
    sw = np.clip(sw, max(prw * min_size_scale, iw * initial_min_size_scale), prw * max_size_scale)
    sh = np.clip(sh, max(prh * min_size_scale, ih * initial_min_size_scale), prh * max_size_scale)

    if aspect_ratio_limit is not None:
        init_ar = max(iw / max(ih, 1e-6), 1e-6)
        prev_ar = max(prw / max(prh, 1e-6), 1e-6)
        min_ar = max(init_ar / aspect_ratio_limit, prev_ar / aspect_ratio_limit)
        max_ar = min(init_ar * aspect_ratio_limit, prev_ar * aspect_ratio_limit)
        area = max(sw * sh, 1.0)
        current_ar = sw / max(sh, 1e-6)
        if current_ar < min_ar:
            sw = np.sqrt(area * min_ar)
            sh = np.sqrt(area / min_ar)
        elif current_ar > max_ar:
            sw = np.sqrt(area * max_ar)
            sh = np.sqrt(area / max_ar)
        sw = np.clip(sw, max(prw * min_size_scale, iw * initial_min_size_scale), prw * max_size_scale)
        sh = np.clip(sh, max(prh * min_size_scale, ih * initial_min_size_scale), prh * max_size_scale)

    return clip_bbox_to_image(np.array([cx - sw / 2, cy - sh / 2, sw, sh], dtype=np.float32), image_shape)


@torch.no_grad()
def track_sequence(
    model: nn.Module,
    frame_paths: List[Path],
    initial_bbox: np.ndarray,
    device: torch.device,
    base_scale: float,
    expanded_scale: float,
    edge_margin: float,
    size_alpha: float,
    min_size_scale: float,
    max_size_scale: float,
    initial_min_size_scale: float,
    aspect_ratio_limit: Optional[float],
    smooth_alpha: float,
    drift_threshold: float,
    jump_blend_alpha: float,
) -> np.ndarray:
    predictions = np.zeros((len(frame_paths), 4), dtype=np.float32)
    predictions[0] = initial_bbox.astype(np.float32)
    previous_bbox = predictions[0].copy()
    current_scale = base_scale

    for fi in range(1, len(frame_paths)):
        image = read_image_rgb(frame_paths[fi])
        crop, ci = crop_search_region(image, previous_bbox, scale=current_scale, output_size=IMAGE_SIZE)
        norm_bbox = predict_bbox_in_crop(model, crop, device=device)
        pred_bbox = crop_to_frame_coordinates(norm_bbox, ci)

        near_edge = (
            norm_bbox[0] < edge_margin
            or norm_bbox[1] < edge_margin
            or norm_bbox[0] + norm_bbox[2] > 1 - edge_margin
            or norm_bbox[1] + norm_bbox[3] > 1 - edge_margin
        )
        current_scale = expanded_scale if near_edge else base_scale

        pred_bbox = stabilize_bbox_prediction(
            pred_bbox,
            previous_bbox,
            predictions[0],
            image.shape,
            size_alpha=size_alpha,
            min_size_scale=min_size_scale,
            max_size_scale=max_size_scale,
            initial_min_size_scale=initial_min_size_scale,
            aspect_ratio_limit=aspect_ratio_limit,
        )

        if smooth_alpha < 1.0:
            pred_bbox = (smooth_alpha * pred_bbox + (1.0 - smooth_alpha) * previous_bbox).astype(np.float32)
            pred_bbox = clip_bbox_to_image(pred_bbox, image.shape)

        dd = np.sqrt(
            (bbox_center(pred_bbox)[0] - bbox_center(previous_bbox)[0]) ** 2
            + (bbox_center(pred_bbox)[1] - bbox_center(previous_bbox)[1]) ** 2
        )
        if dd > drift_threshold * max(float(previous_bbox[2]), float(previous_bbox[3])):
            if jump_blend_alpha > 0.0:
                pred_bbox = (
                    jump_blend_alpha * pred_bbox + (1.0 - jump_blend_alpha) * previous_bbox
                ).astype(np.float32)
                pred_bbox = clip_bbox_to_image(pred_bbox, image.shape)
            else:
                pred_bbox = previous_bbox.copy()

        predictions[fi] = pred_bbox
        previous_bbox = pred_bbox.copy()

    return predictions


def make_grid(full: bool) -> List[Dict[str, float]]:
    if not full:
        grid = {
            "base_scale": [2.0],
            "expanded_scale": [2.4, 2.5, 2.6],
            "edge_margin": [0.08, 0.10, 0.12],
            "size_alpha": [0.78, 0.80, 0.82],
            "min_size_scale": [0.55],
            "max_size_scale": [1.50, 1.60],
            "initial_min_size_scale": [0.40],
            "aspect_ratio_limit": [1.35, 1.45, 1.55],
            "smooth_alpha": [1.0],
            "drift_threshold": [1.35, 1.45, 1.60],
            "jump_blend_alpha": [0.0],
        }
    else:
        grid = {
            "base_scale": [1.8, 2.0, 2.2],
            "expanded_scale": [2.3, 2.5, 2.8, 3.0],
            "edge_margin": [0.08, 0.10, 0.12, 0.15],
            "size_alpha": [0.75, 0.80, 0.85],
            "min_size_scale": [0.45, 0.55, 0.65],
            "max_size_scale": [1.4, 1.6, 1.8],
            "initial_min_size_scale": [0.30, 0.40, 0.50],
            "aspect_ratio_limit": [1.35, 1.45, 1.60],
            "smooth_alpha": [1.0, 0.95],
            "drift_threshold": [1.35, 1.45, 1.60],
            "jump_blend_alpha": [0.0, 0.25, 0.40],
        }

    keys = list(grid.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def evaluate_config(
    config: Dict[str, float],
    model: nn.Module,
    sequences: Dict[str, Tuple[List[Path], np.ndarray]],
    device: torch.device,
) -> Dict[str, float]:
    sequence_metrics = []
    row = dict(config)

    for sequence_name, (frame_paths, gt) in sequences.items():
        preds = track_sequence(
            model=model,
            frame_paths=frame_paths,
            initial_bbox=gt[0],
            device=device,
            **config,
        )
        metrics = evaluate_sequence(preds, gt)
        sequence_metrics.append(metrics)
        row[f"{sequence_name}_iou"] = metrics["mean_iou"]
        row[f"{sequence_name}_success"] = metrics["success_rate_0.5"]

    row["mean_iou"] = float(np.mean([m["mean_iou"] for m in sequence_metrics]))
    row["success_rate_0.5"] = float(np.mean([m["success_rate_0.5"] for m in sequence_metrics]))
    row["avg_center_error"] = float(np.mean([m["avg_center_error"] for m in sequence_metrics]))
    row["failure_count"] = int(np.sum([m["failure_count"] for m in sequence_metrics]))
    total_frames = int(sum(len(gt) for _, gt in sequences.values()))
    failure_rate = row["failure_count"] / max(total_frames, 1)
    normalized_center_error = row["avg_center_error"] / 100.0
    row["failure_rate"] = float(failure_rate)
    row["robust_score"] = float(
        row["mean_iou"] + 0.35 * row["success_rate_0.5"] - 0.25 * failure_rate - 0.03 * normalized_center_error
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--full", action="store_true", help="Run the larger grid. Default is a smaller quick grid.")
    parser.add_argument("--max-combos", type=int, default=None)
    parser.add_argument("--sequences", nargs="*", default=None, help="Optional validation sequence subset.")
    parser.add_argument("--resume", action="store_true", help="Append to existing CSV and skip completed configs.")
    parser.add_argument(
        "--sort-by",
        choices=["robust_score", "mean_iou", "success_rate_0.5"],
        default="robust_score",
        help="Column used to rank configs in the output CSV.",
    )
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")

    _, val_sequences, _ = load_splits(SPLIT_ROOT)
    if args.sequences:
        val_sequences = [s for s in val_sequences if s in set(args.sequences)]
    sequences = {name: load_sequence_with_gt(DATA_ROOT / name) for name in val_sequences}
    print(f"Validation sequences: {list(sequences.keys())}")

    model = load_model(device, args.checkpoint)
    configs = make_grid(full=args.full)
    if args.max_combos is not None:
        configs = configs[: args.max_combos]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed_keys = set()
    rows = []

    if args.resume and args.output.exists():
        existing = pd.read_csv(args.output)
        rows = existing.to_dict("records")
        for row in rows:
            key = json.dumps({k: row[k] for k in configs[0].keys()}, sort_keys=True)
            completed_keys.add(key)
        print(f"Resuming from {len(rows)} existing rows.")

    for idx, config in enumerate(configs, start=1):
        key = json.dumps(config, sort_keys=True)
        if key in completed_keys:
            continue

        print(f"[{idx}/{len(configs)}] {config}")
        row = evaluate_config(config, model, sequences, device)
        rows.append(row)

        df = pd.DataFrame(rows).sort_values(args.sort_by, ascending=False)
        df.to_csv(args.output, index=False)
        best = df.iloc[0]
        print(
            f"  mean_iou={row['mean_iou']:.5f}, success={row['success_rate_0.5']:.5f}, "
            f"fail_rate={row['failure_rate']:.5f}, score={row['robust_score']:.5f}, "
            f"best_{args.sort_by}={best[args.sort_by]:.5f}"
        )

    df = pd.DataFrame(rows).sort_values(args.sort_by, ascending=False)
    df.to_csv(args.output, index=False)
    print("\nTop 10 configs:")
    print(df.head(10).to_string(index=False))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
