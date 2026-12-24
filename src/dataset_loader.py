"""Quản lý tập dữ liệu Corel-1K, kiểm tra ảnh lỗi, tạo metadata.csv và ảnh mẫu."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.preprocessing import TARGET_SIZE, preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "corel-1k"
DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "dataset" / "sample_images"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list_images(folder: Path) -> list[Path]:
    """Liệt kê và sắp xếp ảnh theo thứ tự số (0.jpg, 1.jpg, ..., 10.jpg)."""
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS]
    return sorted(files, key=lambda p: (not p.stem.isdigit(), int(p.stem) if p.stem.isdigit() else p.stem))


def resolve_image_path(filepath: str | Path) -> Path:
    """Chuyển đường dẫn tương đối trong metadata.csv thành đường dẫn đầy đủ."""
    p = Path(filepath)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _build_image_record(cat_dir: Path, img_path: Path) -> dict[str, str]:
    """Tạo bản ghi metadata thống nhất cho một ảnh hợp lệ."""
    rel_path = img_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    return {
        "image_id": f"{cat_dir.name}_{img_path.stem}",
        "filepath": rel_path,
        "category": cat_dir.name,
    }


def validate_dataset(dataset_dir: str | Path = DEFAULT_DATASET_DIR) -> tuple[list[dict], list[dict]]:
    """Duyệt từng danh mục và kiểm tra tất cả ảnh có đọc/tiền xử lý được không."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root}")

    records: list[dict] = []
    errors: list[dict] = []

    for cat_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for img_path in _list_images(cat_dir):
            try:
                arr = preprocess_image(img_path)
                if arr.shape != TARGET_SIZE:
                    raise ValueError(f"Kích thước sau tiền xử lý sai: {arr.shape}")
                records.append(_build_image_record(cat_dir, img_path))
            except Exception as exc:
                errors.append({"filepath": str(img_path), "error": str(exc)})

    return records, errors


def build_metadata_csv(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_csv: str | Path = DEFAULT_METADATA_PATH,
) -> pd.DataFrame:
    """Kiểm tra toàn vẹn dữ liệu và lưu bảng metadata.csv."""
    records, errors = validate_dataset(dataset_dir)
    if errors:
        raise RuntimeError(f"Phát hiện {len(errors)} ảnh lỗi, ví dụ: {errors[0]}")
    if not records:
        raise RuntimeError(f"Không có ảnh hợp lệ trong {dataset_dir}")

    df = pd.DataFrame(records, columns=["image_id", "filepath", "category"])
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    return df


def create_sample_images(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    sample_dir: str | Path = DEFAULT_SAMPLE_DIR,
    per_class: int = 2,
) -> list[Path]:
    """Sao chép mỗi lớp `per_class` ảnh sang dataset/sample_images/ để test nhanh."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root}")
    dest_root = Path(sample_dir)
    copied: list[Path] = []

    for cat_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        cat_dest = dest_root / cat_dir.name
        if cat_dest.is_dir():
            for old_file in _list_images(cat_dest):
                old_file.unlink()
        cat_dest.mkdir(parents=True, exist_ok=True)
        for src_file in _list_images(cat_dir)[:per_class]:
            dst_file = cat_dest / src_file.name
            shutil.copy2(src_file, dst_file)
            copied.append(dst_file)

    return copied


def load_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> pd.DataFrame:
    """Đọc file metadata.csv."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file metadata: {path}")
    return pd.read_csv(path, encoding="utf-8")


def list_sample_images(sample_dir: str | Path = DEFAULT_SAMPLE_DIR) -> list[dict[str, str]]:
    """Lấy danh sách ảnh mẫu phục vụ chọn nhanh trên giao diện."""
    root = Path(sample_dir)
    if not root.is_dir():
        return []
    items: list[dict[str, str]] = []
    for cat_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for img_path in _list_images(cat_dir):
            items.append(_build_image_record(cat_dir, img_path))
    return items


if __name__ == "__main__":
    df = build_metadata_csv()
    samples = create_sample_images()
    print(f"Đã kiểm tra {len(df)} ảnh ({df['category'].nunique()} lớp) -> {DEFAULT_METADATA_PATH}")
    print(f"Đã tạo {len(samples)} ảnh mẫu -> {DEFAULT_SAMPLE_DIR}")
