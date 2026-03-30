from __future__ import annotations

from panic_baseline.models.base import BasePredictor
from panic_baseline.models.simple import AllKnownPredictor, OracleValPredictor, SimpleTexturePredictor


def build_predictor(config: dict) -> BasePredictor:
    name = str(config.get("name", "simple_texture")).lower()

    if name == "all_known":
        return AllKnownPredictor()

    if name == "oracle_val":
        return OracleValPredictor()

    if name == "simple_texture":
        return SimpleTexturePredictor(
            threshold=float(config.get("threshold", 0.22)),
            min_component_size=int(config.get("min_component_size", 64)),
            unknown_bins=int(config.get("unknown_bins", 8)),
            smooth_size=int(config.get("smooth_size", 9)),
        )

    raise ValueError(f"Unknown predictor name: {name}")
