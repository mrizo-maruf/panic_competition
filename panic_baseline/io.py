from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from panic_baseline.utils import dump_json, ensure_dir


def _to_save_dtype(mask: np.ndarray) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"Expected single-channel mask, got shape {mask.shape}")

    if np.issubdtype(mask.dtype, np.floating):
        mask = np.rint(mask)

    mask = mask.astype(np.int64)
    if mask.min() < 0:
        raise ValueError("Semantic mask must be non-negative.")

    max_val = int(mask.max())
    if max_val <= 255:
        return mask.astype(np.uint8)
    if max_val <= 65535:
        return mask.astype(np.uint16)
    return mask.astype(np.uint32)


def save_semantic_mask(path: Path, mask: np.ndarray) -> None:
    save_mask = _to_save_dtype(mask)
    ensure_dir(path.parent)

    if save_mask.dtype == np.uint8:
        Image.fromarray(save_mask, mode="L").save(path)
    elif save_mask.dtype == np.uint16:
        Image.fromarray(save_mask, mode="I;16").save(path)
    else:
        # Pillow supports 32-bit signed integer mode.
        Image.fromarray(save_mask.astype(np.int32), mode="I").save(path)


def write_information_json(path: Path, info: dict) -> None:
    required = [
        "model_name",
        "link_to_paper",
        "link_to_code",
        "network_params",
        "gflops",
        "use_ood_data",
    ]
    payload = {k: str(info.get(k, "")) for k in required}
    dump_json(payload, path)


def create_submission_zip(
    zip_path: Path,
    semantic_dir: Path,
    information_json_path: Path,
    semantic_folder_name: str = "semantic",
) -> None:
    if not semantic_dir.exists():
        raise FileNotFoundError(f"Semantic directory does not exist: {semantic_dir}")
    if not information_json_path.exists():
        raise FileNotFoundError(f"information.json not found: {information_json_path}")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(information_json_path, arcname="information.json")
        for file_path in sorted(semantic_dir.glob("*.png")):
            arcname = f"{semantic_folder_name}/{file_path.name}"
            zf.write(file_path, arcname=arcname)
