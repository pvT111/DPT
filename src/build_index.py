"""Lập chỉ mục (Indexing - Offline): trích xuất Edge, LBP, Gabor cho 1.000 ảnh Corel-1K."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.dataset_loader import DEFAULT_METADATA_PATH, PROJECT_ROOT, load_metadata, resolve_image_path
from src.features.edge import extract_features as extract_edge
from src.features.gabor import extract_features as extract_gabor
from src.features.lbp import extract_features as extract_lbp
from src.preprocessing import preprocess_image

DEFAULT_INDEX_PATH = PROJECT_ROOT / "artifacts" / "features.npz"


def build_feature_index(
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    output_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, object]:
    """Đọc toàn bộ ảnh từ metadata.csv, trích xuất 3 vector đặc trưng và lưu vào .npz."""
    df = load_metadata(metadata_path)
    edge_list, lbp_list, gabor_list = [], [], []

    start_time = time.perf_counter()
    for row in df.itertuples(index=False):
        gray = preprocess_image(resolve_image_path(row.filepath))
        f_edge = extract_edge(gray)
        f_lbp = extract_lbp(gray)
        f_gabor = extract_gabor(gray)

        for vec in (f_edge, f_lbp, f_gabor):
            if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
                raise ValueError(f"Vector đặc trưng không hợp lệ tại ảnh {row.image_id}")

        edge_list.append(f_edge)
        lbp_list.append(f_lbp)
        gabor_list.append(f_gabor)

    elapsed = time.perf_counter() - start_time

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        edge_features=np.vstack(edge_list).astype(np.float32),
        lbp_features=np.vstack(lbp_list).astype(np.float32),
        gabor_features=np.vstack(gabor_list).astype(np.float32),
        image_ids=df["image_id"].to_numpy(dtype=str),
        filepaths=df["filepath"].to_numpy(dtype=str),
        categories=df["category"].to_numpy(dtype=str),
        indexing_time_sec=np.asarray([elapsed], dtype=np.float64),
    )

    return {
        "num_images": len(df),
        "indexing_time_sec": elapsed,
        "output_path": str(out_file),
    }


if __name__ == "__main__":
    info = build_feature_index()
    print(f"Đã lập chỉ mục {info['num_images']} ảnh trong {info['indexing_time_sec']:.2f}s -> {info['output_path']}")
