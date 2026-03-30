#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from panic_baseline.data.panic import PANICDataset
from panic_baseline.models import build_predictor
from panic_baseline.panoptic import merge_panoptic
from panic_baseline.utils import load_yaml
from panic_baseline.visualization import save_prediction_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize PANIC prediction panel for one sample.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline0.yaml"))
    parser.add_argument("--panic-root", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None, choices=["val", "test"])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("preview_panel.png"))
    parser.add_argument("--model", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    data_cfg = cfg.get("data", {})
    model_cfg = dict(cfg.get("model", {}))

    if args.panic_root is not None:
        data_cfg["panic_root"] = str(args.panic_root)
    if args.split is not None:
        data_cfg["split"] = args.split
    if args.model is not None:
        model_cfg["name"] = args.model

    panic_root = Path(data_cfg.get("panic_root", "panic"))
    split = data_cfg.get("split", "val")

    dataset = PANICDataset(panic_root, split=split)
    if args.index < 0 or args.index >= len(dataset):
        raise IndexError(f"Sample index {args.index} is out of range for split={split} (len={len(dataset)}).")

    sample_data = dataset.load_sample_arrays(args.index)
    predictor = build_predictor(model_cfg)
    output = predictor.predict(sample_data["image"], sample=sample_data)

    panoptic = merge_panoptic(
        known_semantic=output.known_semantic,
        unknown_semantic=output.semantic_unknown,
        unknown_instance=output.instance_mask,
    )

    save_prediction_panel(
        output_path=args.output,
        rgb=sample_data["image"],
        unknown_score=output.unknown_score,
        semantic_unknown=output.semantic_unknown,
        instance_mask=output.instance_mask,
        panoptic_merge=panoptic,
    )

    print(f"Saved visualization to: {args.output}")


if __name__ == "__main__":
    main()
