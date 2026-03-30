#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from panic_baseline.evaluation import evaluate_panic_val_from_dir
from panic_baseline.utils import dump_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PANIC val semantic predictions.")
    parser.add_argument("--panic-root", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_panic_val_from_dir(args.panic_root, args.pred_dir)

    if args.output_json is not None:
        dump_json(metrics, args.output_json)

    print("PANIC val metrics")
    for key in [
        "miou_unknown",
        "homogeneity",
        "completeness",
        "num_expected",
        "num_evaluated",
        "num_missing_predictions",
        "num_shape_mismatches",
    ]:
        print(f"{key}: {metrics.get(key)}")


if __name__ == "__main__":
    main()
