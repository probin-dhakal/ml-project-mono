"""Traditional computer-vision feature extraction (HOG, LBP, GLCM) for eye images."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

VALID_FEATURE_SETS = ("hog", "lbp", "glcm", "combined")
DEFAULT_GLCM_PROPERTIES = (
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
)


@dataclass
class FeatureConfig:
    """Serializable configuration for HOG, LBP, and GLCM feature extraction."""

    feature_set: str = "combined"

    # HOG parameters
    hog_orientations: int = 9
    hog_pixels_per_cell: Tuple[int, int] = (16, 16)
    hog_cells_per_block: Tuple[int, int] = (2, 2)
    hog_block_norm: str = "L2-Hys"
    hog_transform_sqrt: bool = True

    # LBP parameters: tuple of (n_points, radius) pairs
    lbp_scales: Tuple[Tuple[int, int], ...] = ((8, 1), (16, 2))
    lbp_method: str = "uniform"

    # GLCM parameters
    glcm_distances: Tuple[int, ...] = (1, 3, 5)
    glcm_angles_deg: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    glcm_levels: int = 64
    glcm_properties: Tuple[str, ...] = DEFAULT_GLCM_PROPERTIES
    glcm_aggregate_angles: bool = True

    def __post_init__(self) -> None:
        if self.feature_set not in VALID_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {VALID_FEATURE_SETS}, got '{self.feature_set}'"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to a plain JSON/Joblib-friendly dictionary."""
        data = asdict(self)
        data["hog_pixels_per_cell"] = list(self.hog_pixels_per_cell)
        data["hog_cells_per_block"] = list(self.hog_cells_per_block)
        data["lbp_scales"] = [list(pair) for pair in self.lbp_scales]
        data["glcm_distances"] = list(self.glcm_distances)
        data["glcm_angles_deg"] = list(self.glcm_angles_deg)
        data["glcm_properties"] = list(self.glcm_properties)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureConfig":
        """Reconstruct FeatureConfig from a plain dictionary."""
        return cls(
            feature_set=str(data.get("feature_set", "combined")),
            hog_orientations=int(data.get("hog_orientations", 9)),
            hog_pixels_per_cell=tuple(data.get("hog_pixels_per_cell", (16, 16))),
            hog_cells_per_block=tuple(data.get("hog_cells_per_block", (2, 2))),
            hog_block_norm=str(data.get("hog_block_norm", "L2-Hys")),
            hog_transform_sqrt=bool(data.get("hog_transform_sqrt", True)),
            lbp_scales=tuple(tuple(p) for p in data.get("lbp_scales", ((8, 1), (16, 2)))),
            lbp_method=str(data.get("lbp_method", "uniform")),
            glcm_distances=tuple(data.get("glcm_distances", (1, 3, 5))),
            glcm_angles_deg=tuple(data.get("glcm_angles_deg", (0.0, 45.0, 90.0, 135.0))),
            glcm_levels=int(data.get("glcm_levels", 64)),
            glcm_properties=tuple(data.get("glcm_properties", DEFAULT_GLCM_PROPERTIES)),
            glcm_aggregate_angles=bool(data.get("glcm_aggregate_angles", True)),
        )


def _to_float_01(image: np.ndarray) -> np.ndarray:
    """Ensure a 2D float32 image normalized to [0, 1]."""
    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")
    arr = image.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Ensure a 2D uint8 grayscale image in [0, 255] for LBP and GLCM."""
    if image.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {image.shape}")
    if image.dtype == np.uint8:
        return image
    arr = image.astype(np.float32)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def extract_hog_features(
    image: np.ndarray,
    config: Optional[FeatureConfig] = None,
    visualize: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Extract Histogram of Oriented Gradients (HOG) features from a 2D image."""
    cfg = config or FeatureConfig()
    img_float = _to_float_01(image)

    if visualize:
        vec, hog_vis = hog(
            img_float,
            orientations=cfg.hog_orientations,
            pixels_per_cell=cfg.hog_pixels_per_cell,
            cells_per_block=cfg.hog_cells_per_block,
            block_norm=cfg.hog_block_norm,
            transform_sqrt=cfg.hog_transform_sqrt,
            visualize=True,
            feature_vector=True,
        )
        return vec.astype(np.float32), hog_vis

    vec = hog(
        img_float,
        orientations=cfg.hog_orientations,
        pixels_per_cell=cfg.hog_pixels_per_cell,
        cells_per_block=cfg.hog_cells_per_block,
        block_norm=cfg.hog_block_norm,
        transform_sqrt=cfg.hog_transform_sqrt,
        visualize=False,
        feature_vector=True,
    )
    return vec.astype(np.float32)


def extract_lbp_features(
    image: np.ndarray,
    config: Optional[FeatureConfig] = None,
    return_map: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Extract normalized Local Binary Pattern (LBP) histogram features."""
    cfg = config or FeatureConfig()
    img_u8 = _to_uint8(image)

    histograms: List[np.ndarray] = []
    primary_lbp_map: Optional[np.ndarray] = None

    for n_points, radius in cfg.lbp_scales:
        lbp_map = local_binary_pattern(
            img_u8, P=n_points, R=radius, method=cfg.lbp_method
        )
        if primary_lbp_map is None:
            primary_lbp_map = lbp_map

        if cfg.lbp_method == "uniform":
            n_bins = n_points + 2
        else:
            n_bins = int(lbp_map.max() + 1)

        hist, _ = np.histogram(
            lbp_map.ravel(),
            bins=n_bins,
            range=(0, n_bins),
        )
        hist = hist.astype(np.float32)
        total = hist.sum()
        if total > 0:
            hist /= total
        histograms.append(hist)

    combined_hist = np.concatenate(histograms).astype(np.float32)
    if return_map:
        assert primary_lbp_map is not None
        return combined_hist, primary_lbp_map
    return combined_hist


def extract_glcm_features(
    image: np.ndarray,
    config: Optional[FeatureConfig] = None,
    return_props_matrix: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, np.ndarray]]]:
    """Extract Gray-Level Co-occurrence Matrix (GLCM) texture properties."""
    cfg = config or FeatureConfig()
    img_u8 = _to_uint8(image)

    levels = cfg.glcm_levels
    if levels < 2 or levels > 256:
        raise ValueError(f"glcm_levels must be in [2, 256], got {levels}")

    if levels == 256:
        quantized = img_u8
    else:
        quantized = np.clip(
            (img_u8.astype(np.float32) * (levels / 256.0)).astype(np.uint8),
            0,
            levels - 1,
        )

    angles_rad = [np.deg2rad(deg) for deg in cfg.glcm_angles_deg]
    glcm = graycomatrix(
        quantized,
        distances=list(cfg.glcm_distances),
        angles=angles_rad,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    features: List[np.ndarray] = []
    props_matrices: Dict[str, np.ndarray] = {}

    for prop in cfg.glcm_properties:
        prop_matrix = graycoprops(glcm, prop)  # shape: (n_distances, n_angles)
        props_matrices[prop] = prop_matrix
        if cfg.glcm_aggregate_angles:
            features.append(prop_matrix.mean(axis=1))
        else:
            features.append(prop_matrix.ravel())

    glcm_vec = np.concatenate(features).astype(np.float32)
    if return_props_matrix:
        return glcm_vec, props_matrices
    return glcm_vec


def extract_features_single(
    image: np.ndarray,
    config: Optional[FeatureConfig] = None,
) -> np.ndarray:
    """Extract HOG, LBP, GLCM, or combined feature vector for a single 2D image."""
    cfg = config or FeatureConfig()
    mode = cfg.feature_set

    if mode == "hog":
        return extract_hog_features(image, cfg)
    if mode == "lbp":
        return extract_lbp_features(image, cfg)
    if mode == "glcm":
        return extract_glcm_features(image, cfg)
    if mode == "combined":
        hog_vec = extract_hog_features(image, cfg)
        lbp_vec = extract_lbp_features(image, cfg)
        glcm_vec = extract_glcm_features(image, cfg)
        return np.concatenate([hog_vec, lbp_vec, glcm_vec]).astype(np.float32)

    raise ValueError(f"Unsupported feature_set: {mode}")


def extract_features_batch(
    images: Sequence[np.ndarray],
    config: Optional[FeatureConfig] = None,
) -> np.ndarray:
    """Extract feature matrix (n_samples, n_features) for a batch of preprocessed images."""
    cfg = config or FeatureConfig()
    if len(images) == 0:
        raise ValueError("Input image batch is empty.")

    vectors = [extract_features_single(img, config=cfg) for img in images]
    return np.vstack(vectors).astype(np.float32)


def extract_all_feature_sets(
    images: Sequence[np.ndarray],
    base_config: Optional[FeatureConfig] = None,
) -> Dict[str, np.ndarray]:
    """Extract HOG, LBP, GLCM, and Combined feature matrices cleanly without recomputing."""
    cfg = base_config or FeatureConfig(feature_set="combined")
    hog_cfg = FeatureConfig(**{**asdict(cfg), "feature_set": "hog"})
    lbp_cfg = FeatureConfig(**{**asdict(cfg), "feature_set": "lbp"})
    glcm_cfg = FeatureConfig(**{**asdict(cfg), "feature_set": "glcm"})

    X_hog = extract_features_batch(images, hog_cfg)
    X_lbp = extract_features_batch(images, lbp_cfg)
    X_glcm = extract_features_batch(images, glcm_cfg)
    X_combined = np.hstack([X_hog, X_lbp, X_glcm]).astype(np.float32)

    return {
        "hog": X_hog,
        "lbp": X_lbp,
        "glcm": X_glcm,
        "combined": X_combined,
    }


def get_feature_names(
    config: Optional[FeatureConfig] = None,
    hog_dim: Optional[int] = None,
) -> List[str]:
    """Build human-readable names for every dimension in the feature vector."""
    cfg = config or FeatureConfig()
    names: List[str] = []

    if cfg.feature_set in ("hog", "combined"):
        if hog_dim is None:
            raise ValueError("hog_dim must be provided when feature_set includes 'hog'.")
        names.extend([f"hog_{i}" for i in range(hog_dim)])

    if cfg.feature_set in ("lbp", "combined"):
        for n_points, radius in cfg.lbp_scales:
            n_bins = n_points + 2 if cfg.lbp_method == "uniform" else n_points
            names.extend([f"lbp_p{n_points}_r{radius}_bin{b}" for b in range(n_bins)])

    if cfg.feature_set in ("glcm", "combined"):
        for prop in cfg.glcm_properties:
            if cfg.glcm_aggregate_angles:
                for dist in cfg.glcm_distances:
                    names.append(f"glcm_{prop}_d{dist}_mean")
            else:
                for dist in cfg.glcm_distances:
                    for deg in cfg.glcm_angles_deg:
                        names.append(f"glcm_{prop}_d{dist}_a{int(deg)}")

    return names


if __name__ == "__main__":
    dummy_img = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    for fset in VALID_FEATURE_SETS:
        f_cfg = FeatureConfig(feature_set=fset)
        feats = extract_features_single(dummy_img, f_cfg)
        print(f"{fset:8s} feature vector shape: {feats.shape}")
