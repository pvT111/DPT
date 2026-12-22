"""Unified image preprocessing module for both offline indexing and online queries."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Union

import cv2
import numpy as np
from PIL import Image

TARGET_SIZE: tuple[int, int] = (128, 128)
VALID_METHODS = ("center_crop", "letterbox")

ImageSource = Union[str, Path, bytes, bytearray, memoryview, BinaryIO, Image.Image, np.ndarray]


def _load_grayscale_array(source: ImageSource) -> np.ndarray:
    """Load an image from path, bytes, stream, PIL Image, or ndarray as 2D uint8 grayscale."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            raise ValueError(f"Image file is empty: {path}")
        img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            raise ValueError(f"Could not decode image file: {path}")
        return _to_uint8_gray(img)

    if isinstance(source, (bytes, bytearray, memoryview)):
        buf = np.frombuffer(source, dtype=np.uint8)
        if buf.size == 0:
            raise ValueError("Empty image byte buffer.")
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            raise ValueError("Could not decode image from byte buffer.")
        return _to_uint8_gray(img)

    if hasattr(source, "read") and callable(source.read):
        if hasattr(source, "seek") and callable(source.seek):
            source.seek(0)
        data = source.read()
        if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
            raise ValueError("Empty or unreadable image stream.")
        return _load_grayscale_array(data)

    if isinstance(source, Image.Image):
        gray_pil = source.convert("L")
        arr = np.asarray(gray_pil, dtype=np.uint8)
        if arr.size == 0:
            raise ValueError("Empty PIL Image.")
        return arr

    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise ValueError("Empty numpy array.")
        return _to_uint8_gray(source)

    raise TypeError(f"Unsupported image source type: {type(source).__name__}")


def _to_uint8_gray(img: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D image array (BGR/BGRA/Gray) into 2D uint8 grayscale."""
    if img.ndim == 2:
        arr = img
    elif img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            arr = img[:, :, 0]
        elif channels == 3:
            arr = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            arr = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got {img.ndim}D.")

    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size else 0.0
        if max_val <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0)
        else:
            arr = np.clip(arr, 0.0, 255.0)
        return arr.astype(np.uint8)

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _center_crop_to_aspect(gray: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Center-crop image to match target aspect ratio without distorting geometry."""
    h, w = gray.shape[:2]
    target_w, target_h = target_size
    target_aspect = target_w / target_h
    current_aspect = w / h

    if abs(current_aspect - target_aspect) < 1e-6:
        return gray

    if current_aspect > target_aspect:
        new_w = max(1, int(round(h * target_aspect)))
        x0 = (w - new_w) // 2
        return gray[:, x0 : x0 + new_w]

    new_h = max(1, int(round(w / target_aspect)))
    y0 = (h - new_h) // 2
    return gray[y0 : y0 + new_h, :]


def _letterbox_to_size(gray: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize proportionally to fit inside target_size and pad borders cleanly."""
    h, w = gray.shape[:2]
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (new_w, new_h), interpolation=interp)

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    return cv2.copyMakeBorder(resized, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE)


def preprocess_image(
    source: ImageSource,
    target_size: tuple[int, int] = TARGET_SIZE,
    method: str = "center_crop",
) -> np.ndarray:
    """Preprocess an image into a standardized grayscale uint8 array of target_size.

    Both offline indexing and online query retrieval must call this exact function
    to guarantee identical geometry, scale, and grayscale luminance.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unsupported preprocessing method '{method}'. Expected one of {VALID_METHODS}.")

    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")

    gray = _load_grayscale_array(source)
    if gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ValueError("Loaded image has zero height or width.")

    if method == "letterbox":
        return _letterbox_to_size(gray, target_size)

    cropped = _center_crop_to_aspect(gray, target_size)
    interp = (
        cv2.INTER_AREA
        if (cropped.shape[1] >= target_w and cropped.shape[0] >= target_h)
        else cv2.INTER_CUBIC
    )
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)
