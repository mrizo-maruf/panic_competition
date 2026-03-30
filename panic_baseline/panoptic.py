from __future__ import annotations

import numpy as np

from panic_baseline.constants import KNOWN_CLASS_ID, PANOPTIC_INSTANCE_OFFSET


def merge_panoptic(
    known_semantic: np.ndarray | None,
    unknown_semantic: np.ndarray,
    unknown_instance: np.ndarray,
    instance_offset: int = PANOPTIC_INSTANCE_OFFSET,
) -> np.ndarray:
    """Merge known semantics with unknown semantic+instance predictions.

    Known area uses semantic id * instance_offset (usually zero for anomaly-only task).
    Unknown area uses semantic id * instance_offset + instance id.
    """
    h, w = unknown_semantic.shape
    if known_semantic is None:
        known_semantic = np.full((h, w), KNOWN_CLASS_ID, dtype=np.int32)

    panoptic = known_semantic.astype(np.int32) * instance_offset

    unknown_mask = unknown_semantic > 0
    if unknown_mask.any():
        if unknown_instance.max() <= 0:
            # Fallback: treat entire unknown region as one instance.
            unknown_instance = unknown_mask.astype(np.int32)
        panoptic[unknown_mask] = (
            unknown_semantic[unknown_mask].astype(np.int32) * instance_offset
            + unknown_instance[unknown_mask].astype(np.int32)
        )
    return panoptic
