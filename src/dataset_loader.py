"""Dataset management, validation, metadata generation, and sample image utilities."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from src.preprocessing import preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset" / "corel-1k"
DEFAULT_SAMPLE_DIR = PROJECT_ROOT / "dataset" / "sample_images"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _natural_image_sort_key(path: Path) -> tuple[int, int | str, str]:
    """Sort numeric stems (e.g. 0.jpg, 2.jpg, 10.jpg) naturally before non-numeric names."""
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem), path.name.lower())
    return (1, stem.lower(), path.name.lower())


def _to_project_posix(path: Path) -> str:
    """Convert path to project-relative POSIX string when inside PROJECT_ROOT."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def validate_dataset(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Scan category subdirectories and verify every image decodes cleanly."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    categories = sorted(d for d in root.iterdir() if d.is_dir())
    if not categories:
        raise ValueError(f"No category subdirectories found in: {root}")

    valid_records: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []

    for cat_dir in categories:
        category = cat_dir.name
        image_files = sorted(
            (f for f in cat_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS),
            key=_natural_image_sort_key,
        )
        for img_path in image_files:
            try:
                arr = preprocess_image(img_path)
                if arr.shape != (128, 128) or arr.dtype.name != "uint8":
                    raise ValueError(f"Unexpected preprocessed output: {arr.shape}, {arr.dtype}")
                valid_records.append(
                    {
                        "image_id": f"{category}_{img_path.stem}",
                        "filepath": _to_project_posix(img_path),
                        "category": category,
                    }
                )
            except Exception as exc:
                errors.append({"filepath": str(img_path), "error": str(exc)})

    return valid_records, errors


def build_metadata_csv(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_csv: str | Path = DEFAULT_METADATA_PATH,
) -> pd.DataFrame:
    """Validate dataset integrity and write metadata.csv (image_id, filepath, category)."""
    records, errors = validate_dataset(dataset_dir)
    if errors:
        preview = "; ".join(f"{e['filepath']}: {e['error']}" for e in errors[:5])
        raise RuntimeError(f"Found {len(errors)} corrupted/invalid image(s): {preview}")
    if not records:
        raise RuntimeError(f"No valid images found in {dataset_dir}")

    df = pd.DataFrame(records, columns=["image_id", "filepath", "category"])
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


def create_sample_images(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    sample_dir: str | Path = DEFAULT_SAMPLE_DIR,
    per_class: int = 2,
) -> list[Path]:
    """Copy a fixed number of sample images per category into dataset/sample_images/."""
    root = Path(dataset_dir)
    dest_root = Path(sample_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    dest_root.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []

    for cat_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        image_files = sorted(
            (f for f in cat_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS),
            key=_natural_image_sort_key,
        )
        cat_dest = dest_root / cat_dir.name
        cat_dest.mkdir(parents=True, exist_ok=True)
        for src_file in image_files[:per_class]:
            dst_file = cat_dest / src_file.name
            shutil.copy2(src_file, dst_file)
            copied.append(dst_file)

    return copied


def load_metadata(metadata_path: str | Path = DEFAULT_METADATA_PATH) -> pd.DataFrame:
    """Load metadata.csv and validate required columns."""
    path = Path(metadata_path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    df = pd.read_csv(path, encoding="utf-8")
    required = {"image_id", "filepath", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    return df


def resolve_image_path(filepath: str | Path) -> Path:
    """Resolve a project-relative or absolute image path."""
    p = Path(filepath)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def list_sample_images(sample_dir: str | Path = DEFAULT_SAMPLE_DIR) -> list[dict[str, str]]:
    """Return sorted sample images metadata for quick selection in the UI."""
    root = Path(sample_dir)
    if not root.is_dir():
        return []
    items: list[dict[str, str]] = []
    for cat_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        files = sorted(
            (f for f in cat_dir.iterdir() if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS),
            key=_natural_image_sort_key,
        )
        for img_path in files:
            items.append(
                {
                    "image_id": f"{cat_dir.name}_{img_path.stem}",
                    "filepath": _to_project_posix(img_path),
                    "category": cat_dir.name,
                }
            )
    return items


if __name__ == "__main__":
    df = build_metadata_csv()
    samples = create_sample_images()
    print(f"Validated {len(df)} images across {df['category'].nunique()} categories.")
    print(f"Wrote metadata to {DEFAULT_METADATA_PATH} and {len(samples)} samples to {DEFAULT_SAMPLE_DIR}.")
