"""Model evaluation metrics and 300 DPI publication-quality visualizations."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.data_loader import (
    DISPLAY_LABELS,
    create_leakage_free_split,
    discover_dataset,
    get_project_root,
)
from src.feature_extraction import FeatureConfig, extract_all_feature_sets, extract_features_batch
from src.preprocessing import PreprocessingConfig, preprocess_batch
from src.svm_model import load_model_bundle, train_svm_with_grid_search


def evaluate_svm_model(
    pipeline: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    training_time_sec: float = 0.0,
    cv_accuracy_mean: Optional[float] = None,
    cv_accuracy_std: Optional[float] = None,
    cv_roc_auc_mean: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate a fitted SVM pipeline on held-out test data across all 10 metrics."""
    if X_test.shape[0] != len(y_test):
        raise ValueError(
            f"Test sample mismatch: X_test={X_test.shape[0]}, y_test={len(y_test)}"
        )

    start_pred = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    y_scores = pipeline.decision_function(X_test)
    prediction_time_sec = time.perf_counter() - start_pred

    svm_step = pipeline.named_steps.get("svm", pipeline)
    y_proba = None
    if hasattr(pipeline, "predict_proba") and getattr(svm_step, "probability", False):
        y_proba = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    roc_auc_val = float(roc_auc_score(y_test, y_scores))
    avg_precision = float(average_precision_score(y_test, y_scores))

    target_names = [DISPLAY_LABELS[0], DISPLAY_LABELS[1]]
    report_text = classification_report(
        y_test, y_pred, target_names=target_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_test, y_pred, target_names=target_names, output_dict=True, zero_division=0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "roc_auc": roc_auc_val,
        "average_precision": avg_precision,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cv_accuracy_mean": float(cv_accuracy_mean) if cv_accuracy_mean is not None else None,
        "cv_accuracy_std": float(cv_accuracy_std) if cv_accuracy_std is not None else None,
        "cv_roc_auc_mean": float(cv_roc_auc_mean) if cv_roc_auc_mean is not None else None,
        "training_time_sec": float(training_time_sec),
        "prediction_time_sec": float(prediction_time_sec),
        "prediction_time_per_image_ms": float(
            (prediction_time_sec / max(len(y_test), 1)) * 1000.0
        ),
        "n_test_samples": int(len(y_test)),
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
        "y_pred": y_pred,
        "y_scores": y_scores,
        "y_proba": y_proba,
    }


def _prepare_output_path(save_path: Union[str, Path]) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_confusion_matrix(
    cm: Union[np.ndarray, Sequence[Sequence[int]]],
    class_names: Sequence[str] = ("Normal", "Cataract"),
    save_path: Optional[Union[str, Path]] = None,
    title: str = "SVM Confusion Matrix (Held-Out Test Set)",
    dpi: int = 300,
) -> plt.Figure:
    """Plot and optionally save a high-resolution confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    pct = np.divide(cm_arr, np.where(row_sums == 0, 1, row_sums)) * 100.0
    annot = np.empty_like(cm_arr, dtype=object)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            annot[i, j] = f"{cm_arr[i, j]}\n({pct[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        cm_arr,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(_prepare_output_path(save_path), dpi=dpi, bbox_inches="tight")
    return fig


def plot_roc_curve(
    y_test: np.ndarray,
    scores_by_feature: Union[np.ndarray, Dict[str, np.ndarray]],
    selected_feature: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot and optionally save ROC curve(s) across feature configurations or final model."""
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    palette = {
        "hog": "#1f77b4",
        "lbp": "#ff7f0e",
        "glcm": "#2ca02c",
        "combined": "#d62728",
    }

    if isinstance(scores_by_feature, dict):
        for name, scores in scores_by_feature.items():
            fpr, tpr, _ = roc_curve(y_test, scores)
            roc_val = auc(fpr, tpr)
            is_best = name == selected_feature
            label_tag = f"{name.upper()} (AUC = {roc_val:.4f})" + (
                " [Selected]" if is_best else ""
            )
            ax.plot(
                fpr,
                tpr,
                color=palette.get(name, None),
                lw=2.6 if is_best else 1.6,
                linestyle="-" if is_best else "-",
                alpha=1.0 if is_best else 0.85,
                label=label_tag,
            )
    else:
        fpr, tpr, _ = roc_curve(y_test, scores_by_feature)
        roc_val = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            color="#1f77b4",
            lw=2.3,
            label=f"SVM (AUC = {roc_val:.4f})",
        )

    ax.plot([0, 1], [0, 1], color="gray", lw=1.3, linestyle="--", label="Chance (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.03])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", fontsize=9.0)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(_prepare_output_path(save_path), dpi=dpi, bbox_inches="tight")
    return fig


def plot_precision_recall_curve(
    y_test: np.ndarray,
    scores_by_feature: Union[np.ndarray, Dict[str, np.ndarray]],
    selected_feature: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Plot and optionally save Precision-Recall curve(s) for the Cataract positive class."""
    fig, ax = plt.subplots(figsize=(6.4, 5.3))
    palette = {
        "hog": "#1f77b4",
        "lbp": "#ff7f0e",
        "glcm": "#2ca02c",
        "combined": "#d62728",
    }

    if isinstance(scores_by_feature, dict):
        for name, scores in scores_by_feature.items():
            prec_vals, rec_vals, _ = precision_recall_curve(y_test, scores)
            ap_val = average_precision_score(y_test, scores)
            is_best = name == selected_feature
            label_tag = f"{name.upper()} (AP = {ap_val:.4f})" + (
                " [Selected]" if is_best else ""
            )
            ax.plot(
                rec_vals,
                prec_vals,
                color=palette.get(name, None),
                lw=2.6 if is_best else 1.6,
                alpha=1.0 if is_best else 0.85,
                label=label_tag,
            )
    else:
        prec_vals, rec_vals, _ = precision_recall_curve(y_test, scores_by_feature)
        ap_val = average_precision_score(y_test, scores_by_feature)
        ax.plot(
            rec_vals,
            prec_vals,
            color="#d62728",
            lw=2.3,
            label=f"SVM (AP = {ap_val:.4f})",
        )

    baseline = float(np.mean(y_test))
    ax.axhline(
        baseline,
        color="gray",
        lw=1.3,
        linestyle="--",
        label=f"Baseline Prevalence ({baseline:.2f})",
    )
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensitivity)", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curves (Positive Class: Cataract)", fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower left", fontsize=9.0)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(_prepare_output_path(save_path), dpi=dpi, bbox_inches="tight")
    return fig


def plot_feature_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 300,
) -> plt.Figure:
    """Compare HOG, LBP, GLCM, and Combined feature sets on SVM test performance."""
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "specificity", "roc_auc"]
    available_metrics = [m for m in metrics_to_plot if m in comparison_df.columns]

    melted = comparison_df.melt(
        id_vars=["feature_set"],
        value_vars=available_metrics,
        var_name="Metric",
        value_name="Score",
    )
    melted["Feature Set"] = melted["feature_set"].str.upper()

    fig, ax = plt.subplots(figsize=(10.0, 5.4))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Feature Set",
        palette="viridis",
        ax=ax,
    )
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xlabel("Evaluation Metric", fontsize=11)
    ax.set_title(
        "SVM Performance Across Feature Extraction Methods (Held-Out Test Set)",
        fontsize=12.5,
        fontweight="bold",
        pad=26,
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(
        title=None,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=4,
        frameon=True,
        fontsize=9.5,
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2)

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(_prepare_output_path(save_path), dpi=dpi, bbox_inches="tight")
    return fig


def plot_cv_performance(
    cv_scores_by_feature: Dict[str, Sequence[float]],
    save_path: Optional[Union[str, Path]] = None,
    scoring_label: str = "Accuracy",
    dpi: int = 300,
) -> plt.Figure:
    """Visualize cross-validation fold score distributions across feature representations."""
    rows: List[Dict[str, Any]] = []
    for feat_name, scores in cv_scores_by_feature.items():
        for fold_idx, score in enumerate(scores, start=1):
            rows.append(
                {
                    "Feature Set": feat_name.upper(),
                    "Fold": f"Fold {fold_idx}",
                    "Score": float(score),
                }
            )
    cv_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    sns.boxplot(
        data=cv_df,
        x="Feature Set",
        y="Score",
        hue="Feature Set",
        palette="Set2",
        legend=False,
        width=0.5,
        ax=ax,
    )
    sns.stripplot(
        data=cv_df,
        x="Feature Set",
        y="Score",
        color="black",
        size=6,
        alpha=0.75,
        ax=ax,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel(f"Cross-Validation {scoring_label}", fontsize=11)
    ax.set_xlabel("Feature Representation", fontsize=11)
    ax.set_title(
        f"5-Fold Stratified Cross-Validation {scoring_label} (Training Set)",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(_prepare_output_path(save_path), dpi=dpi, bbox_inches="tight")
    return fig


def save_evaluation_metrics(
    metrics_dict: Dict[str, Any],
    metrics_dir: Optional[Union[str, Path]] = None,
    comparison_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Path]:
    """Export final metrics CSV/JSON, classification_report.csv, and feature_comparison.csv."""
    resolved_dir = (
        Path(metrics_dir)
        if metrics_dir is not None
        else get_project_root() / "results" / "metrics"
    )
    resolved_dir.mkdir(parents=True, exist_ok=True)

    serializable = {
        k: v
        for k, v in metrics_dict.items()
        if k not in {"y_pred", "y_scores", "y_proba"}
    }

    json_path = resolved_dir / "evaluation_metrics.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)

    report_csv_path = resolved_dir / "classification_report.csv"
    report_df = pd.DataFrame(metrics_dict["classification_report_dict"]).transpose()
    report_df.index.name = "class_or_avg"
    report_df.to_csv(report_csv_path)

    report_txt_path = resolved_dir / "classification_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as handle:
        handle.write(metrics_dict["classification_report_text"])

    final_csv_path = resolved_dir / "final_metrics.csv"
    summary_row = {
        "accuracy": metrics_dict["accuracy"],
        "precision": metrics_dict["precision"],
        "recall": metrics_dict["recall"],
        "f1_score": metrics_dict["f1_score"],
        "specificity": metrics_dict["specificity"],
        "roc_auc": metrics_dict["roc_auc"],
        "average_precision": metrics_dict["average_precision"],
        "tn": metrics_dict["tn"],
        "fp": metrics_dict["fp"],
        "fn": metrics_dict["fn"],
        "tp": metrics_dict["tp"],
        "cv_accuracy_mean": metrics_dict["cv_accuracy_mean"],
        "cv_accuracy_std": metrics_dict["cv_accuracy_std"],
        "cv_roc_auc_mean": metrics_dict["cv_roc_auc_mean"],
        "training_time_sec": metrics_dict["training_time_sec"],
        "prediction_time_sec": metrics_dict["prediction_time_sec"],
        "prediction_time_per_image_ms": metrics_dict["prediction_time_per_image_ms"],
        "n_test_samples": metrics_dict["n_test_samples"],
    }
    pd.DataFrame([summary_row]).to_csv(final_csv_path, index=False)

    saved: Dict[str, Path] = {
        "metrics_json": json_path,
        "classification_report_csv": report_csv_path,
        "classification_report_txt": report_txt_path,
        "final_metrics_csv": final_csv_path,
    }

    if comparison_df is not None:
        comp_path = resolved_dir / "feature_comparison.csv"
        comparison_df.to_csv(comp_path, index=False)
        saved["feature_comparison_csv"] = comp_path

    return saved


def run_evaluation_workflow(
    bundle_path: Optional[Union[str, Path]] = None,
    random_state: int = 42,
    test_size: float = 0.20,
    cv_splits: int = 5,
) -> Dict[str, Any]:
    """Load the saved SVM bundle and evaluate it cleanly on the held-out test split."""
    project_root = get_project_root()
    figures_dir = project_root / "results" / "figures"
    metrics_dir = project_root / "results" / "metrics"
    predictions_dir = project_root / "results" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_model_bundle(bundle_path)
    prep_cfg = PreprocessingConfig.from_dict(bundle["preprocessing_config"])
    feat_cfg = FeatureConfig.from_dict(bundle["feature_config"])
    selected_feature_set = feat_cfg.feature_set
    pipeline: Pipeline = bundle["pipeline"]

    dataset_df = discover_dataset()
    train_df, test_df, split_report = create_leakage_free_split(
        dataset_df, test_size=test_size, random_state=random_state
    )

    test_imgs, valid_test_paths, _ = preprocess_batch(
        test_df["filepath"].tolist(), config=prep_cfg
    )
    test_valid_df = test_df[test_df["filepath"].isin(valid_test_paths)].reset_index(
        drop=True
    )
    y_test = test_valid_df["label"].to_numpy(dtype=np.int64)

    X_test_selected = extract_features_batch(test_imgs, config=feat_cfg)
    final_metrics = evaluate_svm_model(
        pipeline=pipeline,
        X_test=X_test_selected,
        y_test=y_test,
        training_time_sec=bundle.get("training_time_sec", 0.0),
        cv_accuracy_mean=bundle.get("cv_accuracy_mean", bundle.get("best_cv_score")),
        cv_accuracy_std=bundle.get("cv_accuracy_std", bundle.get("cv_std_score")),
        cv_roc_auc_mean=bundle.get("cv_roc_auc_mean"),
    )

    # Individual feature-set comparison using training data for tuning and test data for scoring
    train_imgs, valid_train_paths, _ = preprocess_batch(
        train_df["filepath"].tolist(), config=prep_cfg
    )
    train_valid_df = train_df[train_df["filepath"].isin(valid_train_paths)].reset_index(
        drop=True
    )
    y_train = train_valid_df["label"].to_numpy(dtype=np.int64)
    groups_train = train_valid_df["near_dup_group_id"].to_numpy(dtype=np.int64)

    base_feat_cfg = FeatureConfig(**{**feat_cfg.to_dict(), "feature_set": "combined"})
    X_train_all = extract_all_feature_sets(train_imgs, base_config=base_feat_cfg)
    X_test_all = extract_all_feature_sets(test_imgs, base_config=base_feat_cfg)

    comparison_rows: List[Dict[str, Any]] = []
    cv_scores_by_feature: Dict[str, Sequence[float]] = {}
    test_scores_by_feature: Dict[str, np.ndarray] = {}

    for feat_name in ("hog", "lbp", "glcm", "combined"):
        if feat_name == selected_feature_set:
            cv_scores_by_feature[feat_name] = bundle.get(
                "cv_accuracy_folds", bundle.get("cv_fold_scores", [])
            )
            test_scores_by_feature[feat_name] = final_metrics["y_scores"]
            comparison_rows.append(
                {
                    "feature_set": feat_name,
                    "feature_dim": X_test_all[feat_name].shape[1],
                    "best_C": bundle["best_params"].get("svm__C"),
                    "best_gamma": str(bundle["best_params"].get("svm__gamma")),
                    "cv_accuracy_mean": final_metrics["cv_accuracy_mean"],
                    "cv_accuracy_std": final_metrics["cv_accuracy_std"],
                    "cv_roc_auc_mean": final_metrics["cv_roc_auc_mean"],
                    "accuracy": final_metrics["accuracy"],
                    "precision": final_metrics["precision"],
                    "recall": final_metrics["recall"],
                    "f1_score": final_metrics["f1_score"],
                    "specificity": final_metrics["specificity"],
                    "roc_auc": final_metrics["roc_auc"],
                    "average_precision": final_metrics["average_precision"],
                    "training_time_sec": final_metrics["training_time_sec"],
                    "prediction_time_per_image_ms": final_metrics[
                        "prediction_time_per_image_ms"
                    ],
                }
            )
        else:
            exp_res = train_svm_with_grid_search(
                X_train=X_train_all[feat_name],
                y_train=y_train,
                cv_splits=cv_splits,
                scoring="accuracy",
                random_state=random_state,
                groups_train=groups_train,
            )
            exp_metrics = evaluate_svm_model(
                pipeline=exp_res["best_pipeline"],
                X_test=X_test_all[feat_name],
                y_test=y_test,
                training_time_sec=exp_res["training_time_sec"],
                cv_accuracy_mean=exp_res["cv_accuracy_mean"],
                cv_accuracy_std=exp_res["cv_accuracy_std"],
                cv_roc_auc_mean=exp_res["cv_roc_auc_mean"],
            )
            cv_scores_by_feature[feat_name] = exp_res["cv_accuracy_folds"]
            test_scores_by_feature[feat_name] = exp_metrics["y_scores"]
            comparison_rows.append(
                {
                    "feature_set": feat_name,
                    "feature_dim": X_test_all[feat_name].shape[1],
                    "best_C": exp_res["best_params"].get("svm__C"),
                    "best_gamma": str(exp_res["best_params"].get("svm__gamma")),
                    "cv_accuracy_mean": exp_res["cv_accuracy_mean"],
                    "cv_accuracy_std": exp_res["cv_accuracy_std"],
                    "cv_roc_auc_mean": exp_res["cv_roc_auc_mean"],
                    "accuracy": exp_metrics["accuracy"],
                    "precision": exp_metrics["precision"],
                    "recall": exp_metrics["recall"],
                    "f1_score": exp_metrics["f1_score"],
                    "specificity": exp_metrics["specificity"],
                    "roc_auc": exp_metrics["roc_auc"],
                    "average_precision": exp_metrics["average_precision"],
                    "training_time_sec": exp_metrics["training_time_sec"],
                    "prediction_time_per_image_ms": exp_metrics[
                        "prediction_time_per_image_ms"
                    ],
                }
            )

    comparison_df = pd.DataFrame(comparison_rows)

    plot_confusion_matrix(
        final_metrics["confusion_matrix"],
        title=f"SVM Confusion Matrix ({selected_feature_set.upper()} Features)",
        save_path=figures_dir / "confusion_matrix.png",
    )
    plot_roc_curve(
        y_test,
        test_scores_by_feature,
        selected_feature=selected_feature_set,
        save_path=figures_dir / "roc_curve.png",
    )
    plot_precision_recall_curve(
        y_test,
        test_scores_by_feature,
        selected_feature=selected_feature_set,
        save_path=figures_dir / "precision_recall_curve.png",
    )
    plot_feature_comparison(
        comparison_df,
        save_path=figures_dir / "feature_comparison.png",
    )
    plot_cv_performance(
        cv_scores_by_feature,
        scoring_label="Accuracy",
        save_path=figures_dir / "cv_performance.png",
    )
    plt.close("all")

    saved_metrics = save_evaluation_metrics(
        final_metrics,
        metrics_dir=metrics_dir,
        comparison_df=comparison_df,
    )

    # Save held-out test set predictions CSV
    test_pred_df = pd.DataFrame(
        {
            "relative_path": test_valid_df["relative_path"],
            "filepath": test_valid_df["filepath"],
            "true_label": [DISPLAY_LABELS[int(y)] for y in y_test],
            "true_index": y_test,
            "predicted_label": [DISPLAY_LABELS[int(y)] for y in final_metrics["y_pred"]],
            "predicted_index": final_metrics["y_pred"],
            "correct": final_metrics["y_pred"] == y_test,
            "decision_score": final_metrics["y_scores"],
            "calibrated_prob_cataract": (
                final_metrics["y_proba"] if final_metrics["y_proba"] is not None else np.nan
            ),
        }
    )
    test_predictions_path = predictions_dir / "test_predictions.csv"
    test_pred_df.to_csv(test_predictions_path, index=False)

    return {
        "split_report": split_report,
        "selected_feature_set": selected_feature_set,
        "final_metrics": final_metrics,
        "comparison_df": comparison_df,
        "saved_metrics": saved_metrics,
        "test_predictions_path": test_predictions_path,
        "test_predictions_df": test_pred_df,
    }


if __name__ == "__main__":
    results = run_evaluation_workflow()
    m = results["final_metrics"]
    print(f"=== Final SVM Test Evaluation (Feature Set: {results['selected_feature_set'].upper()}) ===")
    print(f"  Accuracy        : {m['accuracy']:.4f}")
    print(f"  Precision       : {m['precision']:.4f}")
    print(f"  Recall          : {m['recall']:.4f}")
    print(f"  F1-score        : {m['f1_score']:.4f}")
    print(f"  Specificity     : {m['specificity']:.4f}")
    print(f"  ROC-AUC         : {m['roc_auc']:.4f}")
    print(f"  CV Accuracy     : {m['cv_accuracy_mean']:.4f} +/- {m['cv_accuracy_std']:.4f}")
    print(f"  Training Time   : {m['training_time_sec']:.3f} s")
    print(f"  Prediction Time : {m['prediction_time_sec']:.4f} s ({m['prediction_time_per_image_ms']:.2f} ms/img)")
    print("\nClassification Report:\n")
    print(m["classification_report_text"])
    print("\nFeature Comparison:\n")
    print(results["comparison_df"].to_string(index=False))
