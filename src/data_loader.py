"""Dataset discovery, validation, duplicate detection, and leakage-free splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_TO_LABEL: Dict[str, int] = {"normal": 0, "cataract": 1}
LABEL_TO_CLASS: Dict[int, str] = {0: "normal", 1: "cataract"}
DISPLAY_LABELS: Dict[int, str] = {0: "Normal", 1: "Cataract"}


def get_project_root() -> Path:
    """Return the root directory of the project."""
    return Path(__file__).resolve().parent.parent


def get_dataset_dir(dataset_dir: Optional[Union[str, Path]] = None) -> Path:
    """Resolve and verify the dataset directory without modifying its contents."""
    if dataset_dir is not None:
        resolved = Path(dataset_dir).expanduser().resolve()
    else:
        resolved = get_project_root() / "dataset"

    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found at '{resolved}'. "
            "Run commands from the project root or pass dataset_dir explicitly."
        )
    return resolved


def compute_md5(file_path: Union[str, Path]) -> str:
    """Compute the MD5 hash of a file to identify exact byte-level duplicates."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(gray_image: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate checks."""
    resized = cv2.resize(gray_image, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bit_value = 0
    for bit in diff.flatten():
        bit_value = (bit_value << 1) | int(bool(bit))
    return bit_value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Compute Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def validate_image_file(
    file_path: Union[str, Path],
) -> Tuple[bool, Optional[Tuple[int, int, int]], Optional[str], Optional[int]]:
    """Validate that an image file is readable, non-empty, and has valid dimensions.

    Returns:
        (is_valid, (height, width, channels), error_message, dhash)
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return False, None, "File does not exist", None
    if path.stat().st_size == 0:
        return False, None, "Empty file (0 bytes)", None

    try:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except Exception as exc:  # pragma: no cover - defensive guard
        return False, None, f"OpenCV read error: {exc}", None

    if image is None or image.size == 0:
        return False, None, "Unreadable or corrupted image", None

    if image.ndim == 2:
        height, width = image.shape
        channels = 1
        gray = image
    elif image.ndim == 3:
        height, width, channels = image.shape
        if channels == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif channels == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image[:, :, 0]
    else:
        return False, None, f"Unsupported array rank: {image.ndim}", None

    if height <= 0 or width <= 0:
        return False, None, f"Invalid spatial dimensions: {(height, width)}", None

    dhash = compute_dhash(gray)
    return True, (height, width, channels), None, dhash


def _infer_class_and_split(
    file_path: Path, dataset_root: Path
) -> Tuple[Optional[str], str]:
    """Infer class name and original split ('train', 'test', or 'unspecified') from path."""
    rel_parts = [part.lower() for part in file_path.relative_to(dataset_root).parts[:-1]]
    class_name: Optional[str] = None
    original_split = "unspecified"

    for part in rel_parts:
        if part in CLASS_TO_LABEL:
            class_name = part
        elif part in {"train", "training"}:
            original_split = "train"
        elif part in {"test", "testing", "val", "validation"}:
            original_split = "test"

    return class_name, original_split


class _UnionFind:
    """Lightweight disjoint-set structure to group related/near-duplicate images."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _assign_duplicate_groups(
    df: pd.DataFrame, near_dup_threshold: int = 4
) -> pd.DataFrame:
    """Annotate exact MD5 duplicate groups and near-duplicate dHash clusters."""
    df = df.copy()
    md5_to_group: Dict[str, int] = {}
    exact_groups: List[int] = []
    for md5_val in df["md5"]:
        if md5_val not in md5_to_group:
            md5_to_group[md5_val] = len(md5_to_group)
        exact_groups.append(md5_to_group[md5_val])
    df["exact_dup_group_id"] = exact_groups

    n = len(df)
    uf = _UnionFind(n)

    # Link identical MD5 rows first
    by_md5: Dict[str, List[int]] = {}
    for idx, md5_val in enumerate(df["md5"]):
        by_md5.setdefault(md5_val, []).append(idx)
    for indices in by_md5.values():
        for idx in indices[1:]:
            uf.union(indices[0], idx)

    # Link near-duplicates using dHash Hamming distance among valid images
    valid_indices = [idx for idx, ok in enumerate(df["is_valid"]) if ok]
    dhashes = df["dhash"].tolist()
    if near_dup_threshold >= 0:
        for i_pos, idx_a in enumerate(valid_indices):
            hash_a = dhashes[idx_a]
            if hash_a is None:
                continue
            for idx_b in valid_indices[i_pos + 1 :]:
                hash_b = dhashes[idx_b]
                if hash_b is None:
                    continue
                if hamming_distance(int(hash_a), int(hash_b)) <= near_dup_threshold:
                    uf.union(idx_a, idx_b)

    root_to_cluster: Dict[int, int] = {}
    near_groups: List[int] = []
    for idx in range(n):
        root = uf.find(idx)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(root_to_cluster)
        near_groups.append(root_to_cluster[root])

    df["near_dup_group_id"] = near_groups
    return df


def discover_dataset(
    dataset_dir: Optional[Union[str, Path]] = None,
    check_corrupted: bool = True,
    near_dup_threshold: int = 4,
) -> pd.DataFrame:
    """Scan the dataset directory, validate images, and detect exact/near duplicates.

    Args:
        dataset_dir: Optional custom dataset path. Defaults to `<project_root>/dataset`.
        check_corrupted: If True, opens every image with OpenCV to verify integrity.
        near_dup_threshold: Max 64-bit dHash Hamming distance to treat images as near-duplicates.

    Returns:
        DataFrame with one row per discovered image file.
    """
    dataset_root = get_dataset_dir(dataset_dir)
    records: List[Dict[str, Any]] = []

    all_files = sorted(
        p for p in dataset_root.rglob("*") if p.is_file() and not p.name.startswith(".")
    )

    for file_path in all_files:
        ext = file_path.suffix.lower()
        if ext not in VALID_IMAGE_EXTENSIONS:
            continue

        class_name, original_split = _infer_class_and_split(file_path, dataset_root)
        if class_name is None:
            continue

        md5_val = compute_md5(file_path)
        file_size = file_path.stat().st_size

        if check_corrupted:
            is_valid, shape, error_msg, dhash = validate_image_file(file_path)
        else:
            is_valid, shape, error_msg, dhash = True, None, None, None

        height, width, channels = shape if shape is not None else (None, None, None)

        records.append(
            {
                "filepath": str(file_path),
                "relative_path": str(file_path.relative_to(dataset_root)),
                "filename": file_path.name,
                "original_split": original_split,
                "class_name": class_name,
                "label": CLASS_TO_LABEL[class_name],
                "extension": ext,
                "file_size_bytes": file_size,
                "width": width,
                "height": height,
                "channels": channels,
                "md5": md5_val,
                "dhash": dhash,
                "is_valid": is_valid,
                "error": error_msg,
            }
        )

    if not records:
        raise RuntimeError(
            f"No valid class image folders ('normal', 'cataract') found under '{dataset_root}'."
        )

    df = pd.DataFrame(records)
    return _assign_duplicate_groups(df, near_dup_threshold=near_dup_threshold)


def summarize_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a structured summary of class counts, integrity, and train-test leakage."""
    valid_df = df[df["is_valid"]].copy()
    corrupt_df = df[~df["is_valid"]].copy()

    class_counts = valid_df["class_name"].value_counts().to_dict()
    split_class_counts = (
        valid_df.groupby(["original_split", "class_name"])
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    unique_md5_by_class = (
        valid_df.groupby("class_name")["md5"].nunique().to_dict()
    )

    train_hashes = set(valid_df.loc[valid_df["original_split"] == "train", "md5"])
    test_rows = valid_df[valid_df["original_split"] == "test"]
    leaked_test_rows = int(test_rows["md5"].isin(train_hashes).sum()) if len(test_rows) else 0

    cross_class_md5 = int(
        (valid_df.groupby("md5")["class_name"].nunique() > 1).sum()
    )

    return {
        "total_files": int(len(df)),
        "valid_files": int(len(valid_df)),
        "corrupted_files": int(len(corrupt_df)),
        "extensions": valid_df["extension"].value_counts().to_dict(),
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "unique_md5_total": int(valid_df["md5"].nunique()),
        "unique_md5_by_class": {k: int(v) for k, v in unique_md5_by_class.items()},
        "exact_duplicate_files": int(len(valid_df) - valid_df["md5"].nunique()),
        "near_duplicate_clusters": int(valid_df["near_dup_group_id"].nunique()),
        "cross_class_md5_conflicts": cross_class_md5,
        "original_split_class_counts": split_class_counts,
        "original_test_total": int(len(test_rows)),
        "original_test_exact_leaked_in_train": leaked_test_rows,
    }


def create_leakage_free_split(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    deduplicate_exact: bool = True,
    group_near_duplicates: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Create a stratified 80/20 train-test split free of exact and near-duplicate leakage.

    If exact duplicates exist across original folders, deduplication keeps one canonical
    image per MD5 hash. When `group_near_duplicates` is True, StratifiedGroupKFold keeps
    perceptually near-duplicate clusters in the same split.
    """
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5, got {test_size}")

    clean_df = df[df["is_valid"]].copy()
    clean_df = clean_df.sort_values(
        by=["class_name", "original_split", "relative_path"]
    ).reset_index(drop=True)

    # Drop any cross-class conflicting MD5 hashes if present
    md5_class_counts = clean_df.groupby("md5")["class_name"].nunique()
    conflicting_hashes = set(md5_class_counts[md5_class_counts > 1].index)
    if conflicting_hashes:
        clean_df = clean_df[~clean_df["md5"].isin(conflicting_hashes)].reset_index(drop=True)

    removed_exact_duplicates = 0
    if deduplicate_exact:
        before_count = len(clean_df)
        clean_df = clean_df.drop_duplicates(subset=["md5"], keep="first").reset_index(drop=True)
        removed_exact_duplicates = before_count - len(clean_df)

    if group_near_duplicates and clean_df["near_dup_group_id"].nunique() >= 5:
        n_splits = max(2, int(round(1.0 / test_size)))
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        splits = list(
            sgkf.split(clean_df, clean_df["label"], groups=clean_df["near_dup_group_id"])
        )
        # Select fold whose class ratio & size best match the requested test_size
        best_idx = min(
            range(len(splits)),
            key=lambda i: abs((len(splits[i][1]) / len(clean_df)) - test_size),
        )
        train_idx, test_idx = splits[best_idx]
        train_df = clean_df.iloc[train_idx].reset_index(drop=True)
        test_df = clean_df.iloc[test_idx].reset_index(drop=True)
        split_method = f"StratifiedGroupKFold(n_splits={n_splits}, group=near_dup_group_id)"
    else:
        train_df, test_df = train_test_split(
            clean_df,
            test_size=test_size,
            stratify=clean_df["label"],
            random_state=random_state,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        split_method = "Stratified train_test_split"

    md5_overlap = len(set(train_df["md5"]).intersection(set(test_df["md5"])))
    group_overlap = len(
        set(train_df["near_dup_group_id"]).intersection(set(test_df["near_dup_group_id"]))
    )

    split_report = {
        "split_method": split_method,
        "random_state": random_state,
        "deduplicated_exact": deduplicate_exact,
        "removed_exact_duplicates": int(removed_exact_duplicates),
        "total_clean_samples": int(len(clean_df)),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "train_ratio": round(len(train_df) / max(len(clean_df), 1), 4),
        "test_ratio": round(len(test_df) / max(len(clean_df), 1), 4),
        "train_class_counts": train_df["class_name"].value_counts().to_dict(),
        "test_class_counts": test_df["class_name"].value_counts().to_dict(),
        "md5_overlap_between_splits": int(md5_overlap),
        "near_dup_group_overlap_between_splits": int(group_overlap),
    }
    return train_df, test_df, split_report


def load_image_bgr(file_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk in OpenCV BGR format with clear error handling."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: '{path}'")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image (corrupted or unsupported): '{path}'")
    return image


def load_images_from_dataframe(
    df: pd.DataFrame, path_column: str = "filepath"
) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """Load BGR images and labels from a dataset DataFrame, skipping unreadable files."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    valid_paths: List[str] = []

    for row in df.itertuples(index=False):
        filepath = getattr(row, path_column)
        label = int(getattr(row, "label"))
        try:
            img = load_image_bgr(filepath)
            images.append(img)
            labels.append(label)
            valid_paths.append(filepath)
        except Exception:
            continue

    return images, labels, valid_paths


if __name__ == "__main__":
    dataset_df = discover_dataset()
    summary = summarize_dataset(dataset_df)
    print("=== Dataset Inspection Summary ===")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    train_split, test_split, report = create_leakage_free_split(dataset_df)
    print("\n=== Leakage-Free Split Report ===")
    for key, value in report.items():
        print(f"  {key}: {value}")
