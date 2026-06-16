from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_bbox_file(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        values = [float(value) for value in line.replace(",", " ").split()]
        if len(values) != 4:
            raise ValueError(f"Invalid bbox line in {path}: {line}")
        rows.append(values)
    return np.asarray(rows, dtype=np.float32)


def frame_paths(sequence_path: Path) -> list[Path]:
    image_dir = sequence_path / "img"
    paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise FileNotFoundError(f"No image frames found under {image_dir}")
    return paths


def load_predictions(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    required = ["x", "y", "w", "h"]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return df[required].to_numpy(dtype=np.float32)


def draw_box(image: np.ndarray, bbox: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    x, y, w, h = bbox.astype(float)
    x1, y1 = int(round(x)), int(round(y))
    x2, y2 = int(round(x + w)), int(round(y + h))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    label_y = max(0, y1 - text_h - baseline - 6)
    cv2.rectangle(image, (x1, label_y), (x1 + text_w + 8, label_y + text_h + baseline + 6), color, -1)
    cv2.putText(image, label, (x1 + 4, label_y + text_h + 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def resize_to_width(image: np.ndarray, width: int | None) -> np.ndarray:
    if width is None or image.shape[1] <= width:
        return image

    scale = width / image.shape[1]
    height = int(round(image.shape[0] * scale))
    height -= height % 2
    width -= width % 2
    return cv2.resize(image, (width, max(2, height)), interpolation=cv2.INTER_AREA)


def selected_indices(total: int, max_frames: int | None, stride: int) -> Iterable[int]:
    indices = range(0, total, max(1, stride))
    if max_frames is None:
        return indices
    return list(indices)[:max_frames]


def create_video(args: argparse.Namespace) -> Path:
    sequence_path = args.data_root / args.sequence
    frames = frame_paths(sequence_path)
    prediction_path = args.predictions_root / args.split / f"{args.sequence}_predictions.csv"
    predictions = load_predictions(prediction_path)

    gt_path = sequence_path / "groundtruth_rect.txt"
    ground_truth = read_bbox_file(gt_path) if args.split == "validation" and gt_path.exists() and not args.no_gt else None

    total = min(len(frames), len(predictions))
    if ground_truth is not None:
        total = min(total, len(ground_truth))

    if total == 0:
        raise ValueError(f"No aligned frames/predictions found for {args.sequence}")

    first_frame = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first_frame is None:
        raise FileNotFoundError(f"Could not read image: {frames[0]}")
    first_frame = resize_to_width(first_frame, args.width)
    height, width = first_frame.shape[:2]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {args.output}")

    for output_frame_idx, frame_idx in enumerate(selected_indices(total, args.max_frames, args.stride), start=1):
        image = cv2.imread(str(frames[frame_idx]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {frames[frame_idx]}")

        if ground_truth is not None:
            draw_box(image, ground_truth[frame_idx], (0, 180, 0), "GT")
        draw_box(image, predictions[frame_idx], (0, 0, 255), "Pred")

        cv2.putText(
            image,
            f"{args.sequence}  frame {frame_idx + 1}",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        image = resize_to_width(image, args.width)
        writer.write(image)

    writer.release()
    print(f"Saved {output_frame_idx} frames to {args.output}")
    return args.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an MP4 tracking demo from saved prediction CSVs.")
    parser.add_argument("--sequence", default="Fish", help="Sequence name, for example Fish or TestSeq1.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--data-root", type=Path, default=Path("data/sequences"))
    parser.add_argument("--predictions-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, default=Path("media/fish_validation_demo.mp4"))
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=220, help="Limit output length for GitHub-friendly files.")
    parser.add_argument("--stride", type=int, default=1, help="Use every Nth frame.")
    parser.add_argument("--width", type=int, default=960, help="Downscale video to this width when frames are wider.")
    parser.add_argument("--no-gt", action="store_true", help="Do not draw validation ground-truth boxes.")
    return parser.parse_args()


if __name__ == "__main__":
    create_video(parse_args())
