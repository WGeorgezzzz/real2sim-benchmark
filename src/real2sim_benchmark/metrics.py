from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image

def read_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

def read_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8) > 127

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse == 0 else float(10 * math.log10(1.0 / mse))

def ssim(a: np.ndarray, b: np.ndarray) -> float | None:
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return None
    return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))

def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a).astype(bool)
    bb = np.asarray(b).astype(bool)
    union = np.logical_or(aa, bb).sum()
    return 1.0 if union == 0 else float(np.logical_and(aa, bb).sum() / union)

def depth_mae_mm(a: np.ndarray, b: np.ndarray, valid: np.ndarray | None = None) -> float:
    aa, bb = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    m = np.isfinite(aa) & np.isfinite(bb)
    if valid is not None:
        m &= np.asarray(valid).astype(bool)
    if not m.any():
        raise ValueError("no valid depth pixels")
    return float(np.mean(np.abs(aa[m] - bb[m])) * 1000.0)

def aggregate(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {"count": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)), "min": float(a.min()), "max": float(a.max())}
