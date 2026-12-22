"""Offline indexing script: extracts Edge, LBP, and Gabor features for Corel-1K."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.dataset_loader import (
    DEFAULT_METADATA_PATH,
    PROJECT_ROOT,
    load_metadata,
    resolve_image_path,
)
from src.features.edge import extract_features as extract_edge
from src.features.gabor import extract_features as extract_gabor
from src.features.lbp import extract_features as extract_lbp
from src.preprocessing import preprocess_image

DEFAULT_INDEX_PATH = PROJECT_ROOT / "artifacts" / "features.npz"


def build_feature_index(
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    output_path: str | Path = DEFAULT_INDEX_PATH,
) -> dict[str, object]:
    """Preprocess all dataset images, extract 3 feature sets, and save to .npz."""
    df = load_metadata(metadata_path)
    total = len(df)
    if total == 0:
        raise RuntimeError("Metadata contains 0 images.")

    edge_list: list[np.ndarray] = []
    lbp_list: list[np.ndarray] = []
    gabor_list: list[np.ndarray] = []

    start_time = time.perf_counter()
    for row in df.itertuples(index=False):
        img_path = resolve_image_path(row.filepath)
        gray = preprocess_image(img_path)

        f_edge = extract_edge(gray)
        f_lbp = extract_lbp(gray)
        f_gabor = extract_gabor(gray)

        for name, vec in (("edge", f_edge), ("lbp", f_lbp), ("gabor", f_gabor)):
            if vec.ndim != 1 or vec.size == 0 or not np.all(np.isfinite(vec)):
                raise ValueError(f"Invalid {name} feature vector for {row.image_id}")

        edge_list.append(f_edge)
        lbp_list.append(f_lbp)
        gabor_list.append(f_gabor)

    elapsed = time.perf_counter() - start_time

    edge_matrix = np.vstack(edge_list).astype(np.float32)
    lbp_matrix = np.vstack(lbp_list).astype(np.float32)
    gabor_matrix = np.vstack(gabor_list).astype(np.float32)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        edge_features=edge_matrix,
        lbp_features=lbp_matrix,
        gabor_features=gabor_matrix,
        image_ids=df["image_id"].to_numpy(dtype=str),
        filepaths=df["filepath"].to_numpy(dtype=str),
        categories=df["category"].to_numpy(dtype=str),
        indexing_time_sec=np.asarray([elapsed], dtype=np.float64),
    )

    return {
        "num_images": total,
        "edge_shape": edge_matrix.shape,
        "lbp_shape": lbp_matrix.shape,
        "gabor_shape": gabor_matrix.shape,
        "indexing_time_sec": elapsed,
        "output_path": str(out_file),
    }


if __name__ == "__main__":
    summary = build_feature_index()
    print(f"Indexed {summary['num_images']} images in {summary['indexing_time_sec']:.2f}s")
    print(
        f"Shapes -> Edge: {summary['edge_shape']}, "
        f"LBP: {summary['lbp_shape']}, Gabor: {summary['gabor_shape']}"
    )
    print(f"Saved index to: {summary['output_path']}")
