from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile


@dataclass(frozen=True)
class PANICSample:
    image_path: Path
    semantic_path: Path | None
    instance_path: Path | None

    @property
    def output_filename(self) -> str:
        # Competition expects exactly the same filename as input image.
        return self.image_path.name


class PANICDataset:
    def __init__(self, root: str | Path, split: str = "val") -> None:
        self.root = Path(root)
        self.split = split
        self.image_dir = self.root / split / "image"
        self.semantic_dir = self.root / split / "semantic"
        self.instance_dir = self.root / split / "instance"

        if not self.image_dir.exists():
            raise FileNotFoundError(f"PANIC image directory not found: {self.image_dir}")

        self.samples = self._build_samples()

    def _build_samples(self) -> list[PANICSample]:
        samples: list[PANICSample] = []
        for image_path in sorted(self.image_dir.glob("*.png")):
            semantic_path = None
            instance_path = None

            # Example:
            # image: .../foo.png.png
            # sem:   .../foo.png_label_ground-truth_semantic.png
            prefix = image_path.stem
            sem_candidate = self.semantic_dir / f"{prefix}_label_ground-truth_semantic.png"
            ins_candidate = self.instance_dir / f"{prefix}_label_ground-truth_instance.png"

            if sem_candidate.exists():
                semantic_path = sem_candidate
            if ins_candidate.exists():
                instance_path = ins_candidate

            samples.append(
                PANICSample(
                    image_path=image_path,
                    semantic_path=semantic_path,
                    instance_path=instance_path,
                )
            )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> PANICSample:
        return self.samples[idx]

    @staticmethod
    def load_rgb(path: Path) -> np.ndarray:
        try:
            return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
        except OSError:
            # PANIC contains at least one truncated PNG in the test split.
            # Retry with Pillow's truncated-image mode so full runs do not crash.
            previous = ImageFile.LOAD_TRUNCATED_IMAGES
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            try:
                return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES = previous

    @staticmethod
    def load_mask(path: Path) -> np.ndarray:
        return np.array(Image.open(path))

    @staticmethod
    def image_size(path: Path) -> tuple[int, int]:
        with Image.open(path) as image:
            width, height = image.size
        return int(height), int(width)

    def load_sample_arrays(self, idx: int) -> dict:
        sample = self[idx]
        image = self.load_rgb(sample.image_path)

        semantic = None
        instance = None
        if sample.semantic_path is not None:
            semantic = self.load_mask(sample.semantic_path).astype(np.int32)
        if sample.instance_path is not None:
            instance = self.load_mask(sample.instance_path).astype(np.int32)

        return {
            "sample": sample,
            "image": image,
            "semantic": semantic,
            "instance": instance,
        }
