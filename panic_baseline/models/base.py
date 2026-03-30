from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from panic_baseline.types import PredictionOutput


class BasePredictor(ABC):
    @abstractmethod
    def predict(self, image: np.ndarray, sample: dict | None = None) -> PredictionOutput:
        raise NotImplementedError
