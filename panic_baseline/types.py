from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PredictionOutput:
    unknown_score: np.ndarray
    semantic_unknown: np.ndarray
    instance_mask: np.ndarray
    known_semantic: np.ndarray | None = None
