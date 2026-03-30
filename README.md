# PANIC Baseline 0 (Competition Skeleton)

This repo now contains a competition-ready baseline scaffold for **PANIC anomaly segmentation**.

## What is implemented

- `Cityscapes` dataset loader (`panic_baseline/data/cityscapes.py`)
- `PANIC` dataset loader for `val` and `test` (`panic_baseline/data/panic.py`)
- Codabench-format writer:
  - semantic PNG masks
  - `information.json`
  - final submission zip (`semantic/` + `information.json`)
- Local PANIC-val evaluation wrapper (`mIoU`, `homogeneity`, `completeness`)
- Visualization panel:
  - RGB
  - unknown score
  - semantic unknown classes
  - instance masks
  - final panoptic merge
- One-command experiment launcher with reproducibility artifacts:
  - resolved config
  - seed
  - git commit hash / dirty flag
  - metrics JSON

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## One-command run

```bash
python scripts/run_experiment.py --config configs/baseline0.yaml
```

Artifacts are written under `runs/<timestamp>_baseline0/`:

- `config_resolved.yaml`
- `run_metadata.json`
- `metrics.json` (for `val` split)
- `predictions/semantic/*.png`
- `information.json`
- `submission.zip`
- `visualizations/*_panel.png`

## Evaluate an existing prediction folder

```bash
python scripts/evaluate_panic_val.py \
  --panic-root panic \
  --pred-dir runs/<run>/predictions/semantic
```

## Visualize one sample

```bash
python scripts/visualize_panic_sample.py \
  --config configs/baseline0.yaml \
  --index 0 \
  --output preview_panel.png
```

## Notes

- By default, submission zip uses `semantic/` folder name.
- If Codabench expects `semantics/`, set:

```yaml
submission:
  semantic_folder_name: semantics
```

- `oracle_val` model is included only for pipeline sanity checks on validation split.
