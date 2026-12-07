"""Support Vector Machine (SVM) training, tuning, and artifact persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data_loader import (
    CLASS_TO_LABEL,
    DISPLAY_LABELS,
    LABEL_TO_CLASS,
    create_leakage_free_split,
    discover_dataset,
    get_project_root,
)
from src.feature_extraction import FeatureConfig, extract_all_feature_sets
from src.preprocessing import PreprocessingConfig, preprocess_batch


DEFAULT_PARAM_GRID: Dict[str, Any] = {
    "svm__kernel": ["rbf"],
    "svm__C": [0.1, 1.0, 10.0, 50.0, 100.0],
    "svm__gamma": ["scale", "auto", 0.01, 0.001, 0.0001],
}


def build_svm_pipeline(
    probability: bool = True,
    random_state: int = 42,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
) -> Pipeline:
    """Create a Scikit-learn Pipeline combining StandardScaler and RBF SVC."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    probability=probability,
                    class_weight=class_weight,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_svm_with_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    param_grid: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    cv_splits: int = 5,
    scoring: str = "accuracy",
    probability: bool = True,
    random_state: int = 42,
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    groups_train: Optional[np.ndarray] = None,
    n_jobs: int = -1,
    verbose: int = 0,
) -> Dict[str, Any]:
    """Tune and train an RBF SVM pipeline strictly on training data using GridSearchCV.

    Uses StratifiedGroupKFold when `groups_train` is supplied to keep near-duplicate
    image groups in the same CV fold; otherwise uses StratifiedKFold.
    Tracks both cross-validation accuracy and ROC-AUC, refitting on `scoring`.
    """
    if X_train.shape[0] != len(y_train):
        raise ValueError(
            f"Sample mismatch: X_train has {X_train.shape[0]} rows, y_train has {len(y_train)}."
        )

    pipeline = build_svm_pipeline(
        probability=probability,
        random_state=random_state,
        class_weight=class_weight,
    )
    grid = param_grid if param_grid is not None else DEFAULT_PARAM_GRID

    if groups_train is not None and len(np.unique(groups_train)) >= cv_splits:
        cv_splitter = StratifiedGroupKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        cv_strategy_name = f"StratifiedGroupKFold(n_splits={cv_splits})"
    else:
        cv_splitter = StratifiedKFold(
            n_splits=cv_splits, shuffle=True, random_state=random_state
        )
        cv_strategy_name = f"StratifiedKFold(n_splits={cv_splits})"

    multi_scoring = {"accuracy": "accuracy", "roc_auc": "roc_auc"}
    if scoring not in multi_scoring:
        multi_scoring[scoring] = scoring

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring=multi_scoring,
        cv=cv_splitter,
        refit=scoring,
        n_jobs=n_jobs,
        verbose=verbose,
        return_train_score=True,
    )

    start_time = time.perf_counter()
    if groups_train is not None and isinstance(cv_splitter, StratifiedGroupKFold):
        search.fit(X_train, y_train, groups=groups_train)
    else:
        search.fit(X_train, y_train)
    training_time_sec = time.perf_counter() - start_time

    cv_results_df = pd.DataFrame(search.cv_results_)
    best_idx = int(search.best_index_)
    fold_scores = [
        float(cv_results_df.loc[best_idx, f"split{k}_test_{scoring}"])
        for k in range(cv_splits)
    ]
    fold_accuracy_scores = [
        float(cv_results_df.loc[best_idx, f"split{k}_test_accuracy"])
        for k in range(cv_splits)
    ]
    fold_roc_auc_scores = [
        float(cv_results_df.loc[best_idx, f"split{k}_test_roc_auc"])
        for k in range(cv_splits)
    ]

    best_pipeline: Pipeline = search.best_estimator_
    scaler: StandardScaler = best_pipeline.named_steps["scaler"]
    svm_classifier: SVC = best_pipeline.named_steps["svm"]

    return {
        "best_pipeline": best_pipeline,
        "scaler": scaler,
        "svm_classifier": svm_classifier,
        "best_params": dict(search.best_params_),
        "best_cv_score": float(search.best_score_),
        "cv_std_score": float(cv_results_df.loc[best_idx, f"std_test_{scoring}"]),
        "cv_fold_scores": fold_scores,
        "cv_accuracy_mean": float(cv_results_df.loc[best_idx, "mean_test_accuracy"]),
        "cv_accuracy_std": float(cv_results_df.loc[best_idx, "std_test_accuracy"]),
        "cv_accuracy_folds": fold_accuracy_scores,
        "cv_roc_auc_mean": float(cv_results_df.loc[best_idx, "mean_test_roc_auc"]),
        "cv_roc_auc_std": float(cv_results_df.loc[best_idx, "std_test_roc_auc"]),
        "cv_roc_auc_folds": fold_roc_auc_scores,
        "cv_strategy": cv_strategy_name,
        "scoring": scoring,
        "training_time_sec": float(training_time_sec),
        "cv_results_df": cv_results_df,
    }


def run_feature_set_experiments(
    X_train_by_feature: Dict[str, np.ndarray],
    y_train: np.ndarray,
    param_grid: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]] = None,
    cv_splits: int = 5,
    scoring: str = "accuracy",
    probability: bool = True,
    random_state: int = 42,
    groups_train: Optional[np.ndarray] = None,
    n_jobs: int = -1,
) -> Dict[str, Dict[str, Any]]:
    """Train and tune an independent SVM model for each feature representation."""
    experiments: Dict[str, Dict[str, Any]] = {}
    for feature_name, X_feat in X_train_by_feature.items():
        result = train_svm_with_grid_search(
            X_train=X_feat,
            y_train=y_train,
            param_grid=param_grid,
            cv_splits=cv_splits,
            scoring=scoring,
            probability=probability,
            random_state=random_state,
            groups_train=groups_train,
            n_jobs=n_jobs,
        )
        result["feature_dim"] = int(X_feat.shape[1])
        experiments[feature_name] = result
    return experiments


def select_best_feature_set(experiments: Dict[str, Dict[str, Any]]) -> str:
    """Select the best feature representation strictly from training CV metrics."""
    if not experiments:
        raise ValueError("Experiments dictionary is empty.")
    return max(
        experiments.keys(),
        key=lambda name: (
            round(experiments[name]["cv_accuracy_mean"], 6),
            round(experiments[name]["cv_roc_auc_mean"], 6),
            -experiments[name]["feature_dim"],
        ),
    )


def save_model_artifacts(
    training_result: Dict[str, Any],
    preprocessing_config: PreprocessingConfig,
    feature_config: FeatureConfig,
    models_dir: Optional[Union[str, Path]] = None,
    metrics_dir: Optional[Union[str, Path]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    """Persist trained SVM model, StandardScaler, pipeline, and configs using Joblib."""
    project_root = get_project_root()
    resolved_models_dir = Path(models_dir) if models_dir else project_root / "models"
    resolved_metrics_dir = (
        Path(metrics_dir) if metrics_dir else project_root / "results" / "metrics"
    )
    resolved_models_dir.mkdir(parents=True, exist_ok=True)
    resolved_metrics_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = resolved_models_dir / "svm_cataract_pipeline.joblib"
    svm_path = resolved_models_dir / "svm_classifier.joblib"
    scaler_path = resolved_models_dir / "feature_scaler.joblib"
    bundle_path = resolved_models_dir / "svm_model_bundle.joblib"
    hyperparams_path = resolved_metrics_dir / "best_hyperparameters.json"

    bundle: Dict[str, Any] = {
        "pipeline": training_result["best_pipeline"],
        "svm_classifier": training_result["svm_classifier"],
        "scaler": training_result["scaler"],
        "best_params": training_result["best_params"],
        "best_cv_score": training_result["best_cv_score"],
        "cv_std_score": training_result["cv_std_score"],
        "cv_fold_scores": training_result["cv_fold_scores"],
        "cv_accuracy_mean": training_result["cv_accuracy_mean"],
        "cv_accuracy_std": training_result["cv_accuracy_std"],
        "cv_accuracy_folds": training_result["cv_accuracy_folds"],
        "cv_roc_auc_mean": training_result["cv_roc_auc_mean"],
        "cv_roc_auc_std": training_result["cv_roc_auc_std"],
        "cv_roc_auc_folds": training_result["cv_roc_auc_folds"],
        "cv_strategy": training_result["cv_strategy"],
        "scoring": training_result["scoring"],
        "training_time_sec": training_result["training_time_sec"],
        "preprocessing_config": preprocessing_config.to_dict(),
        "feature_config": feature_config.to_dict(),
        "class_to_label": dict(CLASS_TO_LABEL),
        "label_to_class": dict(LABEL_TO_CLASS),
        "display_labels": dict(DISPLAY_LABELS),
        "probability_calibrated": bool(
            getattr(training_result["svm_classifier"], "probability", False)
        ),
        "metadata": extra_metadata or {},
    }

    joblib.dump(training_result["best_pipeline"], pipeline_path)
    joblib.dump(training_result["svm_classifier"], svm_path)
    joblib.dump(training_result["scaler"], scaler_path)
    joblib.dump(bundle, bundle_path)

    hyperparams_payload = {
        "selected_feature_set": feature_config.feature_set,
        "best_params": training_result["best_params"],
        "best_cv_score": training_result["best_cv_score"],
        "cv_std_score": training_result["cv_std_score"],
        "cv_accuracy_mean": training_result["cv_accuracy_mean"],
        "cv_accuracy_std": training_result["cv_accuracy_std"],
        "cv_accuracy_folds": training_result["cv_accuracy_folds"],
        "cv_roc_auc_mean": training_result["cv_roc_auc_mean"],
        "cv_roc_auc_std": training_result["cv_roc_auc_std"],
        "cv_roc_auc_folds": training_result["cv_roc_auc_folds"],
        "cv_strategy": training_result["cv_strategy"],
        "scoring": training_result["scoring"],
        "training_time_sec": training_result["training_time_sec"],
        "feature_config": feature_config.to_dict(),
        "preprocessing_config": preprocessing_config.to_dict(),
        "metadata": extra_metadata or {},
    }
    with open(hyperparams_path, "w", encoding="utf-8") as handle:
        json.dump(hyperparams_payload, handle, indent=2)

    return {
        "pipeline": pipeline_path,
        "svm_classifier": svm_path,
        "scaler": scaler_path,
        "bundle": bundle_path,
        "hyperparameters_json": hyperparams_path,
    }


def load_model_bundle(
    bundle_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load the saved SVM model bundle from disk."""
    resolved = (
        Path(bundle_path)
        if bundle_path is not None
        else get_project_root() / "models" / "svm_model_bundle.joblib"
    )
    if not resolved.exists():
        raise FileNotFoundError(
            f"Saved model bundle not found at '{resolved}'. Train the SVM model first."
        )
    return joblib.load(resolved)


def run_training_workflow(
    random_state: int = 42,
    test_size: float = 0.20,
    cv_splits: int = 5,
    scoring: str = "accuracy",
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute data loading, leakage-free splitting, feature extraction, and SVM training.

    Selects the best feature configuration strictly from training cross-validation.
    """
    dataset_df = discover_dataset()
    train_df, test_df, split_report = create_leakage_free_split(
        dataset_df, test_size=test_size, random_state=random_state
    )

    prep_cfg = PreprocessingConfig()
    base_feat_cfg = FeatureConfig(feature_set="combined")

    train_imgs, valid_train_paths, failed_train = preprocess_batch(
        train_df["filepath"].tolist(), config=prep_cfg
    )
    train_valid_df = train_df[train_df["filepath"].isin(valid_train_paths)].reset_index(
        drop=True
    )
    y_train = train_valid_df["label"].to_numpy(dtype=np.int64)
    groups_train = train_valid_df["near_dup_group_id"].to_numpy(dtype=np.int64)

    X_train_dict = extract_all_feature_sets(train_imgs, base_config=base_feat_cfg)

    experiments = run_feature_set_experiments(
        X_train_by_feature=X_train_dict,
        y_train=y_train,
        cv_splits=cv_splits,
        scoring=scoring,
        probability=True,
        random_state=random_state,
        groups_train=groups_train,
    )

    best_feature_set = select_best_feature_set(experiments)
    final_result = experiments[best_feature_set]
    final_feat_cfg = FeatureConfig(
        **{**base_feat_cfg.to_dict(), "feature_set": best_feature_set}
    )

    saved_paths: Dict[str, Path] = {}
    if save_artifacts:
        saved_paths = save_model_artifacts(
            training_result=final_result,
            preprocessing_config=prep_cfg,
            feature_config=final_feat_cfg,
            extra_metadata={
                "split_report": split_report,
                "failed_train_images": len(failed_train),
                "selected_feature_set": best_feature_set,
                "experiment_cv_summary": {
                    name: {
                        "cv_accuracy_mean": res["cv_accuracy_mean"],
                        "cv_accuracy_std": res["cv_accuracy_std"],
                        "cv_roc_auc_mean": res["cv_roc_auc_mean"],
                        "cv_roc_auc_std": res["cv_roc_auc_std"],
                        "best_params": res["best_params"],
                        "training_time_sec": res["training_time_sec"],
                        "feature_dim": res["feature_dim"],
                    }
                    for name, res in experiments.items()
                },
            },
        )

    return {
        "split_report": split_report,
        "train_df": train_valid_df,
        "test_df": test_df,
        "experiments": experiments,
        "best_feature_set": best_feature_set,
        "final_result": final_result,
        "final_feature_config": final_feat_cfg,
        "saved_paths": saved_paths,
    }


if __name__ == "__main__":
    output = run_training_workflow()
    print("=== Feature Extraction Experiment Results (Train CV Only) ===")
    for feat_name, res in output["experiments"].items():
        marker = " <-- SELECTED" if feat_name == output["best_feature_set"] else ""
        print(
            f"  {feat_name:8s} | dim={res['feature_dim']:4d} | "
            f"CV Acc={res['cv_accuracy_mean']:.4f} +/- {res['cv_accuracy_std']:.4f} | "
            f"CV AUC={res['cv_roc_auc_mean']:.4f} | "
            f"time={res['training_time_sec']:.2f}s | params={res['best_params']}{marker}"
        )
    print("\nSaved model artifacts:")
    for key, path in output["saved_paths"].items():
        print(f"  {key}: {path}")
