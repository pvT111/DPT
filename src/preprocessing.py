"""Tiền xử lý ảnh dùng chung cho lập chỉ mục (offline) và truy vấn (online)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

TARGET_SIZE: tuple[int, int] = (128, 128)
ImageSource = Union[str, Path, bytes, Image.Image, np.ndarray]


def _load_grayscale(source: ImageSource) -> np.ndarray:
    """Đọc ảnh từ đường dẫn, bytes, PIL Image hoặc numpy array thành ảnh xám uint8."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")
        raw = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    elif isinstance(source, (bytes, bytearray)):
        buf = np.frombuffer(source, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    elif isinstance(source, Image.Image):
        img = np.asarray(source.convert("L"), dtype=np.uint8)
    elif isinstance(source, np.ndarray):
        if source.ndim == 2:
            img = source.astype(np.uint8)
        elif source.ndim == 3 and source.shape[2] == 3:
            img = cv2.cvtColor(source.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        elif source.ndim == 3 and source.shape[2] == 4:
            img = cv2.cvtColor(source.astype(np.uint8), cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError(f"Kích thước mảng ảnh không hợp lệ: {source.shape}")
    else:
        raise TypeError(f"Không hỗ trợ kiểu dữ liệu ảnh: {type(source).__name__}")

    if img is None or img.size == 0:
        raise ValueError("Không thể đọc dữ liệu ảnh hoặc ảnh bị rỗng.")
    return img


def center_crop_square(gray: np.ndarray) -> np.ndarray:
    """Cắt vuông ở chính giữa ảnh theo cạnh nhỏ nhất để giữ nguyên tỷ lệ hình dạng."""
    h, w = gray.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return gray[y0 : y0 + side, x0 : x0 + side]


def preprocess_image(
    source: ImageSource,
    target_size: tuple[int, int] = TARGET_SIZE,
) -> np.ndarray:
    """Quy trình tiền xử lý chuẩn: đọc ảnh xám -> center-crop vuông -> resize 128x128."""
    gray = _load_grayscale(source)
    cropped = center_crop_square(gray)
    return cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
