"""Reusable inference and prediction interface for the trained Cataract SVM model."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from src.data_loader import DISPLAY_LABELS, VALID_IMAGE_EXTENSIONS, get_project_root
from src.feature_extraction import FeatureConfig, extract_features_single
from src.preprocessing import PreprocessingConfig, preprocess_image
from src.svm_model import load_model_bundle


class CataractPredictor:
    """Reusable predictor wrapping saved preprocessing, feature extraction, scaler, and SVM."""

    def __init__(
        self,
        bundle_path: Optional[Union[str, Path]] = None,
        svm_path: Optional[Union[str, Path]] = None,
        scaler_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if svm_path is not None and scaler_path is not None:
            self.svm_classifier = joblib.load(svm_path)
            self.scaler = joblib.load(scaler_path)
            self.preprocessing_config = PreprocessingConfig()
            self.feature_config = FeatureConfig()
            self.display_labels = dict(DISPLAY_LABELS)
        else:
            bundle = load_model_bundle(bundle_path)
            self.svm_classifier = bundle["svm_classifier"]
            self.scaler = bundle["scaler"]
            self.preprocessing_config = PreprocessingConfig.from_dict(
                bundle["preprocessing_config"]
            )
            self.feature_config = FeatureConfig.from_dict(bundle["feature_config"])
            self.display_labels = {
                int(k): v for k, v in bundle.get("display_labels", DISPLAY_LABELS).items()
            }

        self.probability_calibrated = bool(
            hasattr(self.svm_classifier, "predict_proba")
            and getattr(self.svm_classifier, "probability", False)
        )

    def predict(
        self, image_source: Union[str, Path, np.ndarray]
    ) -> Dict[str, Any]:
        """Predict Normal or Cataract from an eye image path or NumPy array."""
        start_time = time.perf_counter()

        preprocessed = preprocess_image(
            image_source, config=self.preprocessing_config, return_stages=False
        )
        features = extract_features_single(preprocessed, config=self.feature_config)
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        class_index = int(self.svm_classifier.predict(features_scaled)[0])
        decision_score = float(self.svm_classifier.decision_function(features_scaled)[0])

        calibrated_probability: Optional[Dict[str, float]] = None
        if self.probability_calibrated:
            probs = self.svm_classifier.predict_proba(features_scaled)[0]
            calibrated_probability = {
                "normal": float(probs[0]),
                "cataract": float(probs[1]),
            }

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        image_path_str = (
            str(image_source) if isinstance(image_source, (str, Path)) else None
        )

        return {
            "image_path": image_path_str,
            "predicted_label": self.display_labels.get(class_index, str(class_index)),
            "class_index": class_index,
            "decision_score": decision_score,
            "calibrated_probability": calibrated_probability,
            "prediction_time_ms": float(elapsed_ms),
        }

    def predict_batch(
        self,
        image_paths: Sequence[Union[str, Path]],
        output_csv: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """Run inference across multiple image paths and optionally export to CSV."""
        rows: List[Dict[str, Any]] = []
        for path in image_paths:
            try:
                res = self.predict(path)
                probs = res["calibrated_probability"]
                rows.append(
                    {
                        "image_path": res["image_path"],
                        "predicted_label": res["predicted_label"],
                        "class_index": res["class_index"],
                        "decision_score": res["decision_score"],
                        "prob_normal": probs["normal"] if probs else None,
                        "prob_cataract": probs["cataract"] if probs else None,
                        "prediction_time_ms": res["prediction_time_ms"],
                        "error": None,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "image_path": str(path),
                        "predicted_label": None,
                        "class_index": None,
                        "decision_score": None,
                        "prob_normal": None,
                        "prob_cataract": None,
                        "prediction_time_ms": None,
                        "error": str(exc),
                    }
                )

        df = pd.DataFrame(rows)
        if output_csv is not None:
            out_path = Path(output_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
        return df


def predict_eye_image(
    image_source: Union[str, Path, np.ndarray],
    bundle_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Reusable functional API to predict Normal or Cataract from an eye image."""
    predictor = CataractPredictor(bundle_path=bundle_path)
    return predictor.predict(image_source)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Cataract vs Normal from eye image(s) using trained SVM."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to a single eye image.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory of eye images for batch prediction.",
    )
    parser.add_argument(
        "--bundle",
        type=str,
        default=None,
        help="Optional path to svm_model_bundle.joblib.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional CSV path to save batch predictions.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.image is None and args.input_dir is None:
        raise SystemExit("Provide either --image <path> or --input-dir <dir>.")

    predictor = CataractPredictor(bundle_path=args.bundle)
    if args.image is not None:
        result = predictor.predict(args.image)
        print("=== Eye Image Prediction ===")
        for key, value in result.items():
            print(f"  {key}: {value}")

    if args.input_dir is not None:
        input_root = Path(args.input_dir)
        if not input_root.exists() or not input_root.is_dir():
            raise FileNotFoundError(f"Input directory not found: '{input_root}'")
        paths = sorted(
            p
            for p in input_root.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
        )
        default_csv = (
            Path(args.output_csv)
            if args.output_csv
            else get_project_root() / "results" / "predictions" / "batch_predictions.csv"
        )
        pred_df = predictor.predict_batch(paths, output_csv=default_csv)
        print(f"Processed {len(pred_df)} images. Saved predictions to '{default_csv}'.")
        print(pred_df.head(10).to_string(index=False))
