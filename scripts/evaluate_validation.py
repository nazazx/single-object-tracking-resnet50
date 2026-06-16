from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_bbox_line(line: str) -> list[float]:
    return [float(value) for value in line.replace(",", " ").split()]


def read_ground_truth(path: Path) -> np.ndarray:
    rows = [parse_bbox_line(line) for line in path.read_text().splitlines() if line.strip()]
    return np.asarray(rows, dtype=np.float32)


def read_predictions(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    return df[["x", "y", "w", "h"]].to_numpy(dtype=np.float32)


def bbox_center(box: np.ndarray) -> tuple[float, float]:
    x, y, w, h = box.astype(float)
    return x + w / 2, y + h / 2


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax, ay, aw, ah = box_a.astype(float)
    bx, by, bw, bh = box_b.astype(float)

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return float(intersection / union) if union > 0 else 0.0


def evaluate_sequence(predictions: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    total = min(len(predictions), len(ground_truth))
    predictions = predictions[:total]
    ground_truth = ground_truth[:total]

    ious = np.asarray([compute_iou(pred, gt) for pred, gt in zip(predictions, ground_truth)], dtype=np.float32)
    pred_centers = np.asarray([bbox_center(pred) for pred in predictions], dtype=np.float32)
    gt_centers = np.asarray([bbox_center(gt) for gt in ground_truth], dtype=np.float32)
    center_errors = np.linalg.norm(pred_centers - gt_centers, axis=1)

    return {
        "num_frames": int(total),
        "mean_iou": float(ious.mean()),
        "success_rate_0.5": float((ious >= 0.5).mean()),
        "avg_center_error": float(center_errors.mean()),
        "failure_count": int((ious < 0.1).sum()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved validation predictions against ground truth.")
    parser.add_argument("--data-root", type=Path, default=Path("data/sequences"))
    parser.add_argument("--split-file", type=Path, default=Path("data/splits/val.txt"))
    parser.add_argument("--prediction-root", type=Path, default=Path("outputs/validation"))
    parser.add_argument("--output", type=Path, default=None, help="Optional CSV path for the metric table.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequence_names = [line.strip() for line in args.split_file.read_text().splitlines() if line.strip()]

    rows = []
    for sequence_name in sequence_names:
        gt_path = args.data_root / sequence_name / "groundtruth_rect.txt"
        prediction_path = args.prediction_root / f"{sequence_name}_predictions.csv"
        if not prediction_path.exists():
            print(f"Skipping {sequence_name}: missing {prediction_path}")
            continue

        metrics = evaluate_sequence(read_predictions(prediction_path), read_ground_truth(gt_path))
        rows.append({"sequence": sequence_name, **metrics})

    if not rows:
        raise RuntimeError(f"No validation predictions found under {args.prediction_root}")

    df = pd.DataFrame(rows)
    average = {
        "sequence": "AVERAGE",
        "num_frames": int(df["num_frames"].sum()),
        "mean_iou": float(df["mean_iou"].mean()),
        "success_rate_0.5": float(df["success_rate_0.5"].mean()),
        "avg_center_error": float(df["avg_center_error"].mean()),
        "failure_count": int(df["failure_count"].sum()),
    }
    result = pd.concat([df, pd.DataFrame([average])], ignore_index=True)

    print(result.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()
