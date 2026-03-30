.PHONY: run eval viz

run:
	python scripts/run_experiment.py --config configs/baseline0.yaml

eval:
	python scripts/evaluate_panic_val.py --panic-root panic --pred-dir $(PRED_DIR)

viz:
	python scripts/visualize_panic_sample.py --config configs/baseline0.yaml --index 0 --output preview_panel.png
