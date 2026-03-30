from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from panic_baseline.constants import CITYSCAPES_KNOWN_LABEL_IDS


@dataclass(frozen=True)
class CityscapesSample:
    image_path: Path
    semantic_path: Path | None
    instance_path: Path | None


class CityscapesDataset:
    """Minimal Cityscapes loader for known-class training/bootstrap.

    Expected layout:
    - leftImg8bit/{split}/{city}/*_leftImg8bit.png
    - gtFine/{split}/{city}/*_gtFine_labelIds.png
    - gtFine/{split}/{city}/*_gtFine_instanceIds.png
    """

    def __init__(self, root: str | Path, split: str = "train") -> None:
        self.root = Path(root)
        self.split = split
        self.left_dir = self.root / "leftImg8bit" / split
        self.gt_dir = self.root / "gtFine" / split

        if not self.left_dir.exists():
            raise FileNotFoundError(f"Cityscapes leftImg8bit split not found: {self.left_dir}")

        self.samples = self._build_samples()

    def _build_samples(self) -> list[CityscapesSample]:
        samples: list[CityscapesSample] = []
        for image_path in sorted(self.left_dir.glob("*/*_leftImg8bit.png")):
            city = image_path.parent.name
            base = image_path.name.replace("_leftImg8bit.png", "")
            semantic_path = self.gt_dir / city / f"{base}_gtFine_labelIds.png"
            instance_path = self.gt_dir / city / f"{base}_gtFine_instanceIds.png"
            samples.append(
                CityscapesSample(
                    image_path=image_path,
                    semantic_path=semantic_path if semantic_path.exists() else None,
                    instance_path=instance_path if instance_path.exists() else None,
                )
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> CityscapesSample:
        return self.samples[idx]

    @staticmethod
    def load_rgb(path: Path) -> np.ndarray:
        return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)

    @staticmethod
    def load_mask(path: Path) -> np.ndarray:
        return np.array(Image.open(path))

    def load_sample_arrays(self, idx: int) -> dict:
        sample = self[idx]
        image = self.load_rgb(sample.image_path)

        semantic = None
        instance = None
        known_mask = None

        if sample.semantic_path is not None:
            semantic = self.load_mask(sample.semantic_path).astype(np.int32)
            known_mask = np.isin(semantic, list(CITYSCAPES_KNOWN_LABEL_IDS)).astype(np.uint8)

        if sample.instance_path is not None:
            instance = self.load_mask(sample.instance_path).astype(np.int32)

        return {
            "sample": sample,
            "image": image,
            "semantic": semantic,
            "instance": instance,
            "known_mask": known_mask,
        }
