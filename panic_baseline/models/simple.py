from __future__ import annotations

import colorsys

import numpy as np
from scipy import ndimage

from panic_baseline.models.base import BasePredictor
from panic_baseline.types import PredictionOutput


class AllKnownPredictor(BasePredictor):
    def predict(self, image: np.ndarray, sample: dict | None = None) -> PredictionOutput:
        h, w = image.shape[:2]
        return PredictionOutput(
            unknown_score=np.zeros((h, w), dtype=np.float32),
            semantic_unknown=np.zeros((h, w), dtype=np.int32),
            instance_mask=np.zeros((h, w), dtype=np.int32),
            known_semantic=np.zeros((h, w), dtype=np.int32),
        )


class OracleValPredictor(BasePredictor):
    """Debug predictor that copies validation GT labels.

    This is only for validating the pipeline and should never be used for challenge test submission.
    """

    def predict(self, image: np.ndarray, sample: dict | None = None) -> PredictionOutput:
        if sample is None or sample.get("semantic") is None:
            raise ValueError("OracleValPredictor requires PANIC validation semantic annotations.")

        semantic = sample["semantic"].astype(np.int32)
        instance = sample.get("instance")
        if instance is None:
            instance = (semantic > 0).astype(np.int32)
        else:
            instance = instance.astype(np.int32)

        unknown_score = (semantic > 0).astype(np.float32)
        known_semantic = np.zeros_like(semantic, dtype=np.int32)

        return PredictionOutput(
            unknown_score=unknown_score,
            semantic_unknown=semantic,
            instance_mask=instance,
            known_semantic=known_semantic,
        )


class SimpleTexturePredictor(BasePredictor):
    """Weak but deterministic baseline to bootstrap the pipeline.

    It detects texture/edge-heavy regions as candidate unknowns, then clusters components by hue bins.
    """

    def __init__(
        self,
        threshold: float = 0.22,
        min_component_size: int = 64,
        unknown_bins: int = 8,
        smooth_size: int = 9,
    ) -> None:
        self.threshold = float(threshold)
        self.min_component_size = int(min_component_size)
        self.unknown_bins = max(1, int(unknown_bins))
        self.smooth_size = max(1, int(smooth_size))

    def predict(self, image: np.ndarray, sample: dict | None = None) -> PredictionOutput:
        image_f = image.astype(np.float32) / 255.0
        gray = 0.299 * image_f[..., 0] + 0.587 * image_f[..., 1] + 0.114 * image_f[..., 2]

        gx = np.diff(gray, axis=1, append=gray[:, -1:])
        gy = np.diff(gray, axis=0, append=gray[-1:, :])
        grad = np.sqrt(gx * gx + gy * gy)

        local_mean = ndimage.uniform_filter(gray, size=self.smooth_size)
        local_contrast = np.abs(gray - local_mean)

        unknown_score = np.clip(0.65 * grad + 0.35 * local_contrast, 0.0, 1.0).astype(np.float32)
        candidate = unknown_score > self.threshold

        labels, n_components = ndimage.label(candidate)
        if n_components > 0:
            component_ids = np.arange(1, n_components + 1)
            sizes = ndimage.sum(candidate, labels=labels, index=component_ids)
            sizes = np.asarray(sizes, dtype=np.int64)
            keep_ids = component_ids[sizes >= self.min_component_size]
            if len(keep_ids) > 0:
                keep_lookup = np.zeros(n_components + 1, dtype=np.int32)
                keep_lookup[keep_ids] = np.arange(1, len(keep_ids) + 1, dtype=np.int32)
                labels = keep_lookup[labels]
            else:
                labels = np.zeros_like(labels, dtype=np.int32)
        else:
            labels = np.zeros_like(labels, dtype=np.int32)

        semantic_unknown = np.zeros_like(labels, dtype=np.int32)
        instance_mask = labels.astype(np.int32)

        for instance_id in np.unique(instance_mask):
            if instance_id <= 0:
                continue
            region = instance_mask == instance_id
            mean_rgb = image_f[region].mean(axis=0)
            h, _, _ = colorsys.rgb_to_hsv(float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]))
            class_id = min(self.unknown_bins - 1, int(h * self.unknown_bins)) + 1
            semantic_unknown[region] = class_id

        known_semantic = np.zeros_like(semantic_unknown, dtype=np.int32)

        return PredictionOutput(
            unknown_score=unknown_score,
            semantic_unknown=semantic_unknown,
            instance_mask=instance_mask,
            known_semantic=known_semantic,
        )
