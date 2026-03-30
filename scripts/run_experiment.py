#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from panic_baseline.data.cityscapes import CityscapesDataset
from panic_baseline.data.panic import PANICDataset
from panic_baseline.evaluation import evaluate_panic_val_from_dir
from panic_baseline.io import create_submission_zip, save_semantic_mask, write_information_json
from panic_baseline.models import build_predictor
from panic_baseline.panoptic import merge_panoptic
from panic_baseline.utils import (
    dump_json,
    dump_yaml,
    ensure_dir,
    git_commit_hash,
    git_is_dirty,
    load_yaml,
    set_seed,
    timestamp_tag,
)
from panic_baseline.visualization import save_prediction_panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PANIC baseline experiment end-to-end.")
    parser.add_argument("--config", type=Path, default=Path("configs/baseline0.yaml"))
    parser.add_argument("--panic-root", type=Path, default=None)
    parser.add_argument("--split", type=str, default=None, choices=["val", "test"])
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    cfg = copy.deepcopy(cfg)
    data_cfg = cfg.setdefault("data", {})
    model_cfg = cfg.setdefault("model", {})
    exp_cfg = cfg.setdefault("experiment", {})
    eval_cfg = cfg.setdefault("evaluation", {})
    viz_cfg = cfg.setdefault("visualization", {})
    sub_cfg = cfg.setdefault("submission", {})

    if args.panic_root is not None:
        data_cfg["panic_root"] = str(args.panic_root)
    if args.split is not None:
        data_cfg["split"] = args.split
    if args.run_name is not None:
        exp_cfg["name"] = args.run_name
    if args.model is not None:
        model_cfg["name"] = args.model

    panic_root = Path(data_cfg.get("panic_root", "panic"))
    split = data_cfg.get("split", "val")
    seed = int(exp_cfg.get("seed", 1337))

    set_seed(seed)

    run_tag = timestamp_tag()
    run_name = exp_cfg.get("name", "baseline0")
    run_dir = ensure_dir(Path(exp_cfg.get("output_root", "runs")) / f"{run_tag}_{run_name}")

    pred_root = ensure_dir(run_dir / "predictions")
    semantic_dir = ensure_dir(pred_root / "semantic")
    viz_dir = ensure_dir(run_dir / "visualizations")

    resolved_config_path = run_dir / "config_resolved.yaml"
    dump_yaml(cfg, resolved_config_path)

    metadata = {
        "run_name": run_name,
        "seed": seed,
        "timestamp": run_tag,
        "git_commit": git_commit_hash(),
        "git_dirty": git_is_dirty(),
        "panic_root": str(panic_root),
        "split": split,
        "model": model_cfg,
    }

    cityscapes_root = data_cfg.get("cityscapes_root")
    cityscapes_split = data_cfg.get("cityscapes_split", "train")
    if cityscapes_root:
        city_path = Path(cityscapes_root)
        if city_path.exists():
            try:
                city_ds = CityscapesDataset(city_path, split=cityscapes_split)
                metadata["cityscapes_samples"] = len(city_ds)
            except Exception as exc:
                metadata["cityscapes_loader_error"] = str(exc)
        else:
            metadata["cityscapes_samples"] = 0
            metadata["cityscapes_loader_error"] = f"Path does not exist: {city_path}"

    dump_json(metadata, run_dir / "run_metadata.json")

    dataset = PANICDataset(panic_root, split=split)
    predictor = build_predictor(model_cfg)

    save_viz = bool(viz_cfg.get("enabled", True))
    max_viz = int(viz_cfg.get("num_samples", 10))
    failed_images: list[dict] = []

    t0 = time.time()
    for idx in range(len(dataset)):
        sample = dataset[idx]
        try:
            sample_data = dataset.load_sample_arrays(idx)
            image = sample_data["image"]
        except Exception as exc:
            # Keep submission generation alive even if one image is malformed.
            h, w = dataset.image_size(sample.image_path)
            save_semantic_mask(semantic_dir / sample.output_filename, np.zeros((h, w), dtype=np.int32))
            failed_images.append(
                {
                    "filename": sample.output_filename,
                    "error": str(exc),
                    "fallback_prediction": "all_known_zeros",
                }
            )
            print(
                f"[WARN] failed to load {sample.output_filename}; "
                "wrote fallback all-known mask and continued."
            )
            continue

        output = predictor.predict(image=image, sample=sample_data)
        pred_mask = output.semantic_unknown.astype("int32")
        save_semantic_mask(semantic_dir / sample.output_filename, pred_mask)

        if save_viz and idx < max_viz:
            panoptic = merge_panoptic(
                known_semantic=output.known_semantic,
                unknown_semantic=output.semantic_unknown,
                unknown_instance=output.instance_mask,
            )
            out_png = viz_dir / f"{Path(sample.output_filename).stem}_panel.png"
            save_prediction_panel(
                output_path=out_png,
                rgb=image,
                unknown_score=output.unknown_score,
                semantic_unknown=output.semantic_unknown,
                instance_mask=output.instance_mask,
                panoptic_merge=panoptic,
            )

        if idx % 20 == 0 or idx == len(dataset) - 1:
            print(f"[{idx + 1:04d}/{len(dataset):04d}] wrote {sample.output_filename}")

    runtime_s = time.time() - t0

    metrics: dict = {}
    if split == "val" and bool(eval_cfg.get("enabled", True)):
        metrics = evaluate_panic_val_from_dir(panic_root, semantic_dir)
        dump_json(metrics, run_dir / "metrics.json")
    else:
        dump_json({"note": "Validation metrics skipped for non-val split."}, run_dir / "metrics.json")

    info_json = run_dir / "information.json"
    write_information_json(info_json, sub_cfg.get("info", {}))

    zip_path = run_dir / sub_cfg.get("zip_name", "submission.zip")
    if bool(sub_cfg.get("create_zip", True)):
        create_submission_zip(
            zip_path=zip_path,
            semantic_dir=semantic_dir,
            information_json_path=info_json,
            semantic_folder_name=sub_cfg.get("semantic_folder_name", "semantic"),
        )

    run_summary = {
        "runtime_seconds": runtime_s,
        "num_images": len(dataset),
        "split": split,
        "run_dir": str(run_dir),
        "prediction_dir": str(semantic_dir),
        "submission_zip": str(zip_path) if zip_path.exists() else "",
        "num_failed_images": len(failed_images),
        "failed_images": failed_images,
        "metrics": metrics,
    }
    dump_json(run_summary, run_dir / "run_summary.json")

    print("\nRun complete.")
    print(f"Run directory: {run_dir}")
    print(f"Predictions:   {semantic_dir}")
    if zip_path.exists():
        print(f"Submission zip: {zip_path}")
    if metrics:
        print("Metrics:")
        for k in ["miou_unknown", "homogeneity", "completeness", "num_evaluated", "num_missing_predictions"]:
            if k in metrics:
                print(f"  {k}: {metrics[k]}")


if __name__ == "__main__":
    main()
