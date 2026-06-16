# Single-Object Tracking with CNN Bounding-Box Regression

PyTorch implementation of a crop-based single-object tracker for a computer vision assignment. The tracker uses a ResNet50 bounding-box regressor, adaptive search crops, size smoothing, aspect-ratio guards, and drift rejection to predict full-frame object boxes from only the first-frame initialization.

## Demo

Click the preview to watch a validation demo with ground truth and prediction boxes:

[![Fish validation tracking demo preview](media/fish_validation_demo_poster.jpg)](media/fish_validation_demo.mp4)

Test-sequence demos:

- [TestSeq1 tracking demo](media/testseq1_tracking_demo.mp4)
- [TestSeq2 tracking demo](media/testseq2_tracking_demo.mp4)
- [TestSeq3 tracking demo](media/testseq3_tracking_demo.mp4)
- [TestSeq4 tracking demo](media/testseq4_tracking_demo.mp4)
- [TestSeq5 tracking demo](media/testseq5_tracking_demo.mp4)
- [TestSeq6 tracking demo](media/testseq6_tracking_demo.mp4)
- [TestSeq7 tracking demo](media/testseq7_tracking_demo.mp4)

Red boxes are tracker predictions. A validation reference video with ground truth is also available: [Fish validation demo](media/fish_validation_demo.mp4).

## Highlights

- Built a search-region dataset from video frames and frame-level bounding boxes.
- Trained a ResNet50 regressor to predict normalized object boxes inside each crop.
- Converted crop predictions back to full-frame coordinates for sequence tracking.
- Added temporal stabilizers to reduce drift across long sequences.
- Generated validation/test prediction CSV files and visual tracking demos.

## Repository Structure

```text
.
├── student_draft_new.ipynb          # Main notebook: data loading, training, tracking, analysis
├── hyperparam_search_tracking.py    # Tracking hyperparameter search on validation sequences
├── scripts/
│   ├── create_demo_video.py         # Builds MP4 demos from prediction CSVs
│   ├── export_predictions.py        # Optional prediction export with final tracker config
│   └── evaluate_validation.py       # Computes validation tracking metrics
├── data/
│   └── splits/                      # Train/validation/test sequence lists
├── outputs/
│   ├── validation/                  # Saved validation predictions
│   ├── test/                        # Saved test predictions
│   ├── hparam_search/               # Hyperparameter search results
│   └── *.png                        # Result visualizations
└── media/
    ├── testseq*_tracking_demo.mp4   # Short test demos for GitHub/CV
    └── fish_validation_demo.mp4     # Validation demo with GT and prediction boxes
```

The full image dataset, virtual environment, and trained checkpoint are intentionally not tracked in Git. They are large local artifacts and should be downloaded or restored separately.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Expected local data layout:

```text
data/sequences/<SequenceName>/img/0001.jpg
data/sequences/<SequenceName>/groundtruth_rect.txt
data/sequences/<TestSeqName>/init_rect.txt
checkpoint/best_tracking_regressor.pt
```

The notebook includes the original cloud-storage reference for the assignment artifacts. For a public GitHub repo, place large model/data files in Google Drive, GitHub Releases, or another artifact store instead of committing them directly.

## Usage

Open the full experiment notebook:

```bash
jupyter notebook student_draft_new.ipynb
```

Run a small hyperparameter search:

```bash
python hyperparam_search_tracking.py --max-combos 12 --resume
```

Evaluate saved validation predictions:

```bash
python scripts/evaluate_validation.py
```

Create a demo video from saved predictions:

```bash
python scripts/create_demo_video.py \
  --sequence TestSeq1 \
  --split test \
  --output media/testseq1_tracking_demo.mp4 \
  --max-frames 240 \
  --width 960
```

Optionally regenerate validation or test prediction CSVs from the saved checkpoint:

```bash
python scripts/export_predictions.py --split validation
python scripts/export_predictions.py --split test
```

## Current Results

The saved validation predictions achieve an average sequence-level mean IoU of `0.4068` and success rate at IoU 0.5 of `0.4609`. Performance is strong on easier sequences such as Fish, Man, Bolt, Human4, and MountainBike, while heavy occlusion, low contrast, distractors, and accumulated drift remain the main failure cases.

## CV Summary

Single-object visual tracker in PyTorch using ResNet50 bounding-box regression, crop-based inference, temporal stabilization, validation/test CSV generation, and MP4 demo visualization.
