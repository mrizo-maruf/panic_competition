from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _label_to_color(mask: np.ndarray, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    unique = np.unique(mask)
    lut = {0: np.array([0, 0, 0], dtype=np.uint8)}

    for v in unique:
        iv = int(v)
        if iv == 0:
            continue
        lut[iv] = rng.integers(40, 256, size=3, dtype=np.uint8)

    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for v, c in lut.items():
        out[mask == v] = c
    return out


def save_prediction_panel(
    output_path: Path,
    rgb: np.ndarray,
    unknown_score: np.ndarray,
    semantic_unknown: np.ndarray,
    instance_mask: np.ndarray,
    panoptic_merge: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    ax = axes.ravel()

    ax[0].imshow(rgb)
    ax[0].set_title("RGB")
    ax[0].axis("off")

    im = ax[1].imshow(unknown_score, cmap="magma", vmin=0.0, vmax=1.0)
    ax[1].set_title("Unknown Score")
    ax[1].axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.046, pad=0.04)

    ax[2].imshow(_label_to_color(semantic_unknown, seed=11))
    ax[2].set_title("Semantic Unknown Classes")
    ax[2].axis("off")

    ax[3].imshow(_label_to_color(instance_mask, seed=23))
    ax[3].set_title("Instance Masks")
    ax[3].axis("off")

    ax[4].imshow(_label_to_color(panoptic_merge, seed=37))
    ax[4].set_title("Final Panoptic Merge")
    ax[4].axis("off")

    # Keep one slot for overlays or future additions.
    overlay = rgb.copy()
    overlay_mask = semantic_unknown > 0
    overlay[overlay_mask] = (0.65 * overlay[overlay_mask] + 0.35 * np.array([255, 80, 80])).astype(np.uint8)
    ax[5].imshow(overlay)
    ax[5].set_title("Anomaly Overlay")
    ax[5].axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
