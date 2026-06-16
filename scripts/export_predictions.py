from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hyperparam_search_tracking import (  # noqa: E402
    load_model,
    load_sequence_with_gt,
    load_splits,
    parse_bbox_line,
    set_seed,
    get_device,
    track_sequence,
)


CONFIG_KEYS = [
    "base_scale",
    "expanded_scale",
    "edge_margin",
    "size_alpha",
    "min_size_scale",
    "max_size_scale",
    "initial_min_size_scale",
    "aspect_ratio_limit",
    "smooth_alpha",
    "drift_threshold",
    "jump_blend_alpha",
]

DEFAULT_CONFIG = {
    "base_scale": 2.0,
    "expanded_scale": 2.4,
    "edge_margin": 0.08,
    "size_alpha": 0.78,
    "min_size_scale": 0.55,
    "max_size_scale": 1.5,
    "initial_min_size_scale": 0.4,
    "aspect_ratio_limit": 1.45,
    "smooth_alpha": 1.0,
    "drift_threshold": 1.35,
    "jump_blend_alpha": 0.0,
}


def load_test_sequence(sequence_path: Path) -> tuple[list[Path], np.ndarray]:
    frame_paths = sorted(path for path in (sequence_path / "img").iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    init_path = sequence_path / "init_rect.txt"
    bboxes = np.asarray([parse_bbox_line(line) for line in init_path.read_text().splitlines() if line.strip()], dtype=np.float32)
    if len(bboxes) != 1:
        raise ValueError(f"Expected exactly one initial bbox in {init_path}, found {len(bboxes)}")
    return frame_paths, bboxes[0]


def load_config(config_csv: Path | None, sort_by: str) -> dict[str, float]:
    if config_csv is None or not config_csv.exists():
        return DEFAULT_CONFIG.copy()

    df = pd.read_csv(config_csv)
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)

    row = df.iloc[0]
    config = {}
    for key in CONFIG_KEYS:
        value = row[key]
        config[key] = None if pd.isna(value) else float(value)
    return config


def save_predictions_csv(predictions: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "frame": np.arange(1, len(predictions) + 1),
            "x": predictions[:, 0],
            "y": predictions[:, 1],
            "w": predictions[:, 2],
            "h": predictions[:, 3],
        }
    )
    df.to_csv(output_path, index=False)


def filter_sequences(sequence_names: Iterable[str], requested: list[str] | None) -> list[str]:
    sequence_names = list(sequence_names)
    if not requested:
        return sequence_names
    requested_set = set(requested)
    return [name for name in sequence_names if name in requested_set]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export validation or test tracking predictions with the final tracker config.")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--sequences", nargs="*", default=None, help="Optional subset of sequence names.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoint/best_tracking_regressor.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/sequences"))
    parser.add_argument("--split-root", type=Path, default=Path("data/splits"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--config-csv", type=Path, default=Path("outputs/hparam_search/tracking_hparam_results.csv"))
    parser.add_argument("--sort-by", default="robust_score", help="Metric column used when selecting a config row.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed()
    device = get_device()
    model = load_model(device, args.checkpoint)
    config = load_config(args.config_csv, args.sort_by)

    _, validation_sequences, test_sequences = load_splits(args.split_root)
    if args.split == "validation":
        sequence_names = filter_sequences(validation_sequences, args.sequences)
        output_dir = args.output_root / "validation"
    else:
        sequence_names = filter_sequences(test_sequences, args.sequences)
        output_dir = args.output_root / "test"

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {config}")
    print(f"Sequences: {sequence_names}")

    for sequence_name in sequence_names:
        if args.split == "validation":
            frame_paths, ground_truth = load_sequence_with_gt(args.data_root / sequence_name)
            initial_bbox = ground_truth[0]
        else:
            frame_paths, initial_bbox = load_test_sequence(args.data_root / sequence_name)

        predictions = track_sequence(
            model=model,
            frame_paths=frame_paths,
            initial_bbox=initial_bbox,
            device=device,
            **config,
        )
        output_path = output_dir / f"{sequence_name}_predictions.csv"
        save_predictions_csv(predictions, output_path)
        print(f"Saved {len(predictions):4d} frames: {output_path}")


if __name__ == "__main__":
    main()
