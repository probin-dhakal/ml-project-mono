"""OpenCV image preprocessing pipeline for cataract detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.data_loader import discover_dataset


@dataclass
class PreprocessingConfig:
    """Serializable configuration for eye image preprocessing."""

    target_size: Tuple[int, int] = (128, 128)  # (width, height)
    apply_gaussian_blur: bool = True
    gaussian_kernel_size: Tuple[int, int] = (3, 3)
    gaussian_sigma: float = 0.0
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    normalize_pixels: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a plain dictionary."""
        data = asdict(self)
        data["target_size"] = list(self.target_size)
        data["gaussian_kernel_size"] = list(self.gaussian_kernel_size)
        data["clahe_tile_grid_size"] = list(self.clahe_tile_grid_size)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingConfig":
        """Reconstruct configuration from a dictionary."""
        return cls(
            target_size=tuple(data.get("target_size", (128, 128))),
            apply_gaussian_blur=bool(data.get("apply_gaussian_blur", True)),
            gaussian_kernel_size=tuple(data.get("gaussian_kernel_size", (3, 3))),
            gaussian_sigma=float(data.get("gaussian_sigma", 0.0)),
            apply_clahe=bool(data.get("apply_clahe", True)),
            clahe_clip_limit=float(data.get("clahe_clip_limit", 2.0)),
            clahe_tile_grid_size=tuple(data.get("clahe_tile_grid_size", (8, 8))),
            normalize_pixels=bool(data.get("normalize_pixels", True)),
        )


def load_and_validate_image(
    image_source: Union[str, Path, np.ndarray],
) -> np.ndarray:
    """Load an image path or validate a NumPy array into a 3-channel BGR uint8 image."""
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"Image file not found: '{path}'")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.size == 0:
            raise ValueError(f"Image is corrupted or unreadable: '{path}'")
    elif isinstance(image_source, np.ndarray):
        if image_source.size == 0:
            raise ValueError("Provided NumPy image array is empty.")
        image = image_source.copy()
    else:
        raise TypeError(
            f"Expected str, Path, or numpy.ndarray, got {type(image_source).__name__}."
        )

    # Normalize channel layout to 3-channel BGR uint8
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3:
        channels = image.shape[2]
        if channels == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif channels == 1:
            image = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif channels != 3:
            raise ValueError(f"Unsupported channel count: {channels}")
    else:
        raise ValueError(f"Unsupported image dimensions: {image.shape}")

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating) and image.max() <= 1.0:
            image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)

    return image


def resize_image(
    image: np.ndarray, target_size: Tuple[int, int]
) -> np.ndarray:
    """Resize image cleanly using INTER_AREA when shrinking and INTER_LINEAR when enlarging."""
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Invalid target_size: {target_size}")
    src_h, src_w = image.shape[:2]
    interpolation = (
        cv2.INTER_AREA if (src_w > target_w or src_h > target_h) else cv2.INTER_LINEAR
    )
    return cv2.resize(image, (target_w, target_h), interpolation=interpolation)


def preprocess_image(
    image_source: Union[str, Path, np.ndarray],
    config: Optional[PreprocessingConfig] = None,
    return_stages: bool = False,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    """Preprocess an eye image for feature extraction.

    Steps:
        1. Load & validate image (BGR -> RGB).
        2. Resize to consistent target resolution.
        3. Convert to grayscale.
        4. Apply mild Gaussian smoothing to suppress sensor noise without blurring lens opacity.
        5. Apply CLAHE to enhance local pupil/lens contrast.
        6. Normalize pixel intensities to float32 [0.0, 1.0].

    Returns:
        Normalized grayscale float32 image (H, W), or dict of intermediate stages if `return_stages=True`.
    """
    cfg = config or PreprocessingConfig()
    bgr = load_and_validate_image(image_source)
    original_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    resized_rgb = resize_image(original_rgb, cfg.target_size)
    grayscale = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)

    if cfg.apply_gaussian_blur:
        kx, ky = cfg.gaussian_kernel_size
        if kx % 2 == 0 or ky % 2 == 0 or kx < 1 or ky < 1:
            raise ValueError(f"Gaussian kernel sizes must be positive odd integers: {(kx, ky)}")
        denoised = cv2.GaussianBlur(grayscale, (kx, ky), sigmaX=cfg.gaussian_sigma)
    else:
        denoised = grayscale.copy()

    if cfg.apply_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=cfg.clahe_tile_grid_size,
        )
        enhanced = clahe.apply(denoised)
    else:
        enhanced = denoised.copy()

    if cfg.normalize_pixels:
        normalized = enhanced.astype(np.float32) / 255.0
    else:
        normalized = enhanced.astype(np.float32)

    if return_stages:
        return {
            "original_rgb": original_rgb,
            "resized_rgb": resized_rgb,
            "grayscale": grayscale,
            "denoised": denoised,
            "clahe_uint8": enhanced,
            "normalized": normalized,
        }
    return normalized


def preprocess_batch(
    image_paths: Sequence[Union[str, Path]],
    config: Optional[PreprocessingConfig] = None,
) -> Tuple[np.ndarray, List[str], List[Tuple[str, str]]]:
    """Preprocess a sequence of image paths, returning stacked images and any errors."""
    cfg = config or PreprocessingConfig()
    processed_images: List[np.ndarray] = []
    valid_paths: List[str] = []
    failed_records: List[Tuple[str, str]] = []

    for path in image_paths:
        path_str = str(path)
        try:
            img = preprocess_image(path_str, config=cfg, return_stages=False)
            processed_images.append(img)
            valid_paths.append(path_str)
        except Exception as exc:
            failed_records.append((path_str, str(exc)))

    if not processed_images:
        raise RuntimeError("No images could be preprocessed successfully.")

    return np.stack(processed_images, axis=0), valid_paths, failed_records


if __name__ == "__main__":
    df = discover_dataset()
    sample_path = df.loc[df["is_valid"], "filepath"].iloc[0]
    cfg = PreprocessingConfig()
    stages = preprocess_image(sample_path, config=cfg, return_stages=True)
    print(f"Preprocessed sample: {sample_path}")
    for stage_name, arr in stages.items():
        print(
            f"  {stage_name:14s} -> shape={arr.shape}, dtype={arr.dtype}, "
            f"min={arr.min():.3f}, max={arr.max():.3f}"
        )
