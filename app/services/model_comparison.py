"""Multi-model calibration evaluation service for comparing regression models in the web UI."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    Ridge,
    SGDRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from app.services.metrics import (
    func_accuracy_x,
    func_accuracy_y,
    func_precision_x,
    func_presicion_y,
    func_total_accuracy,
)


MODEL_ALIAS_MAP = {
    "Support Vector Regressor": "Support Vector Regressor (Linear)",
}


def resolve_model_name(model_name: Optional[str]) -> str:
    """Resolve UI model names to the canonical comparison key."""
    if not model_name:
        return "Linear Regression"
    return MODEL_ALIAS_MAP.get(model_name, model_name)


def legacy_model_name(model_name: Optional[str]) -> str:
    """Map extended model labels back to keys supported by gaze_tracker.predict."""
    if not model_name:
        return "Linear Regression"
    if model_name.startswith("Support Vector Regressor"):
        return "Support Vector Regressor"
    if model_name in ("Polynomial Ridge (deg 2)", "Huber Regressor (deg 2)"):
        return "Ridge Regression"
    return model_name


NORM_POSE_COLS = [
    "norm_lx",
    "norm_ly",
    "norm_rx",
    "norm_ry",
    "head_yaw",
    "head_pitch",
    "head_roll",
]


def extract_engineered_features(
    df: pd.DataFrame,
    train_ref: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Extract X and Y gaze features using normalized + head-pose landmarks when available."""
    if set(NORM_POSE_COLS).issubset(df.columns) and not df[NORM_POSE_COLS].isna().any().any():
        nlx = df["norm_lx"].values.astype(float)
        nly = df["norm_ly"].values.astype(float)
        nrx = df["norm_rx"].values.astype(float)
        nry = df["norm_ry"].values.astype(float)
        yaw = df["head_yaw"].values.astype(float)
        pitch = df["head_pitch"].values.astype(float)
        roll = df["head_roll"].values.astype(float)
        X_x = np.column_stack([nlx, nrx, nlx - nrx, yaw, pitch, roll])
        X_y = np.column_stack([nly, nry, nly - nry, yaw, pitch, roll])
        return X_x, X_y, (train_ref or {})

    lx = df["left_iris_x"].values.astype(float)
    rx = df["right_iris_x"].values.astype(float)
    ly = df["left_iris_y"].values.astype(float)
    ry = df["right_iris_y"].values.astype(float)

    mean_x = (lx + rx) / 2.0
    diff_x = lx - rx
    mean_y = (ly + ry) / 2.0
    diff_y = ly - ry

    if train_ref is None:
        ref_mean_x = float(np.mean(mean_x))
        ref_mean_y = float(np.mean(mean_y))
        iris_y_scale = float(np.std(mean_y)) + 1e-6
        stats = {
            "ref_mean_x": ref_mean_x,
            "ref_mean_y": ref_mean_y,
            "iris_y_scale": iris_y_scale,
        }
    else:
        ref_mean_x = train_ref["ref_mean_x"]
        ref_mean_y = train_ref["ref_mean_y"]
        iris_y_scale = train_ref["iris_y_scale"]
        stats = train_ref

    rel_x = mean_x - ref_mean_x
    rel_y = mean_y - ref_mean_y
    diff_y_norm = diff_y / iris_y_scale
    rel_y_norm = rel_y / iris_y_scale

    X_x = np.column_stack([diff_x, rel_x])
    X_y = np.column_stack([diff_y_norm, rel_y_norm])
    return X_x, X_y, stats


def build_comparison_models(seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """Construct all 12 regression pipelines for calibration comparison."""
    defs = {
        "Linear Regression": {
            "estimator": LinearRegression(),
            "use_poly": True,
            "family": "Linear",
            "params": {"fit_intercept": True, "degree": 2},
        },
        "Ridge Regression": {
            "estimator": Ridge(alpha=0.5, random_state=seed),
            "use_poly": False,
            "family": "Linear",
            "params": {"alpha": 0.5},
        },
        "Polynomial Ridge (deg 2)": {
            "estimator": Ridge(alpha=1.0, random_state=seed),
            "use_poly": True,
            "family": "Poly-Linear",
            "params": {"alpha": 1.0, "degree": 2},
        },
        "Huber Regressor (deg 2)": {
            "estimator": HuberRegressor(max_iter=1000, alpha=0.01),
            "use_poly": True,
            "family": "Robust",
            "params": {"alpha": 0.01, "epsilon": 1.35, "degree": 2},
        },
        "Lasso Regression": {
            "estimator": Lasso(alpha=0.1, random_state=seed, max_iter=2000),
            "use_poly": False,
            "family": "Linear",
            "params": {"alpha": 0.1},
        },
        "Elastic Net": {
            "estimator": ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=seed, max_iter=2000),
            "use_poly": False,
            "family": "Linear",
            "params": {"alpha": 1.0, "l1_ratio": 0.5},
        },
        "Bayesian Ridge": {
            "estimator": BayesianRidge(alpha_init=1.0, lambda_init=1e-3),
            "use_poly": False,
            "family": "Linear",
            "params": {"alpha_init": 1.0, "lambda_init": 1e-3},
        },
        "SGD Regressor": {
            "estimator": SGDRegressor(
                alpha=0.001, l1_ratio=0.7, max_iter=1000, eta0=0.001, random_state=seed
            ),
            "use_poly": False,
            "family": "Linear",
            "params": {"alpha": 0.001, "l1_ratio": 0.7},
        },
        "Support Vector Regressor (Linear)": {
            "estimator": SVR(kernel="linear", C=1.0),
            "use_poly": False,
            "family": "SVR",
            "params": {"kernel": "linear", "C": 1.0},
        },
        "Support Vector Regressor (RBF)": {
            "estimator": SVR(kernel="rbf", C=10.0, gamma=0.1),
            "use_poly": False,
            "family": "SVR",
            "params": {"kernel": "rbf", "C": 10.0, "gamma": 0.1},
        },
        "Support Vector Regressor (Poly)": {
            "estimator": SVR(kernel="poly", degree=2, C=1.0),
            "use_poly": False,
            "family": "SVR",
            "params": {"kernel": "poly", "degree": 2, "C": 1.0},
        },
        "Random Forest Regressor": {
            "estimator": RandomForestRegressor(
                n_estimators=200,
                max_depth=5,
                min_samples_split=5,
                min_samples_leaf=10,
                random_state=seed,
            ),
            "use_poly": False,
            "family": "Tree",
            "params": {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 10},
        },
    }

    built = {}
    for name, item in defs.items():
        steps = [StandardScaler()]
        if item["use_poly"]:
            steps.append(PolynomialFeatures(degree=2, include_bias=False))
        steps.append(item["estimator"])
        built[name] = {
            "pipeline": make_pipeline(*steps),
            "family": item["family"],
            "params": item["params"],
        }
    return built


def quality_label(mean_error_px: float) -> str:
    """Classify mean pixel error matching app/routes/session.py thresholds."""
    if mean_error_px <= 40:
        return "Excellent"
    if mean_error_px <= 75:
        return "Good"
    if mean_error_px <= 120:
        return "Fair"
    return "Poor"


def _compute_metrics(
    true_x: np.ndarray,
    pred_x: np.ndarray,
    true_y: np.ndarray,
    pred_y: np.ndarray,
    targets: np.ndarray,
    include_points_map: bool = False,
) -> Dict[str, Any]:
    """Compute aggregated metrics and optional per-point canvas overlay map."""
    eval_df = pd.DataFrame({
        "True X": true_x,
        "Predicted X": pred_x,
        "True Y": true_y,
        "Predicted Y": pred_y,
        "Target": targets,
    })

    mean_euclidean = float(func_total_accuracy(eval_df))
    rmse_x = float(func_accuracy_x(eval_df))
    rmse_y = float(func_accuracy_y(eval_df))
    rmse = float(np.sqrt(rmse_x ** 2 + rmse_y ** 2))

    errors = np.sqrt((true_x - pred_x) ** 2 + (true_y - pred_y) ** 2)
    median_error = float(np.median(errors))
    accuracy_50px = float(np.mean(errors <= 50.0) * 100.0)
    accuracy_100px = float(np.mean(errors <= 100.0) * 100.0)

    prec_x_vals = []
    prec_y_vals = []
    points_detail: List[Dict[str, Any]] = []
    points_map: Dict[str, Dict[str, Any]] = {}

    for _, group in eval_df.groupby("Target", sort=False):
        px_sd = float(func_precision_x(group))
        py_sd = float(func_presicion_y(group))
        prec_x_vals.append(px_sd)
        prec_y_vals.append(py_sd)
        pt_acc = float(func_total_accuracy(group))
        pt_sd = (px_sd + py_sd) / 2.0

        tx = float(group["True X"].iloc[0])
        ty = float(group["True Y"].iloc[0])
        pt_errors = np.sqrt(
            (group["True X"] - group["Predicted X"]) ** 2
            + (group["True Y"] - group["Predicted Y"]) ** 2
        )

        points_detail.append({
            "target_x": round(tx, 2),
            "target_y": round(ty, 2),
            "samples": int(len(group)),
            "mean_error_px": round(pt_acc, 2),
            "precision_sd_px": round(pt_sd, 2),
            "accuracy_100px_pct": round(float(np.mean(pt_errors <= 100.0) * 100.0), 2),
        })

        if include_points_map:
            outer_key = str(int(round(tx)))
            inner_key = str(int(round(ty)))
            points_map.setdefault(outer_key, {})[inner_key] = {
                "predicted_x": [round(float(v), 2) for v in group["Predicted X"].tolist()],
                "predicted_y": [round(float(v), 2) for v in group["Predicted Y"].tolist()],
                "PrecisionSD": round(pt_sd, 2),
                "Accuracy": round(pt_acc, 2),
            }

    prec_x = float(np.mean(prec_x_vals)) if prec_x_vals else 0.0
    prec_y = float(np.mean(prec_y_vals)) if prec_y_vals else 0.0
    prec_xy = (prec_x + prec_y) / 2.0

    result: Dict[str, Any] = {
        "mean_euclidean_error_px": round(mean_euclidean, 2),
        "median_error_px": round(median_error, 2),
        "rmse_px": round(rmse, 2),
        "rmse_x_px": round(rmse_x, 2),
        "rmse_y_px": round(rmse_y, 2),
        "accuracy_50px_pct": round(accuracy_50px, 2),
        "accuracy_100px_pct": round(accuracy_100px, 2),
        "precision_x_px": round(prec_x, 2),
        "precision_y_px": round(prec_y, 2),
        "precision_xy_px": round(prec_xy, 2),
        "quality": quality_label(mean_euclidean),
        "points_detail": points_detail,
    }
    if include_points_map:
        result["points_map"] = points_map
    return result


def _measure_single_latency_ms(pipe_x, pipe_y, sample_x: np.ndarray, sample_y: np.ndarray, repeats: int = 20) -> float:
    """Measure average single-frame X+Y prediction latency in milliseconds."""
    sx = sample_x.reshape(1, -1)
    sy = sample_y.reshape(1, -1)
    t0 = time.perf_counter()
    for _ in range(repeats):
        pipe_x.predict(sx)
        pipe_y.predict(sy)
    return round(((time.perf_counter() - t0) * 1000.0) / repeats, 4)


def _evaluate_stratified(df: pd.DataFrame, base_pipeline, seed: int = 42) -> Dict[str, Any]:
    """Run stratified 80/20 split and return metrics + per-point canvas map."""
    target_counts = df["target_group"].value_counts()
    can_stratify = (target_counts >= 2).all() and len(df) >= 10
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df["target_group"] if can_stratify else None,
        random_state=seed,
    )

    X_train_x, X_train_y, train_ref = extract_engineered_features(train_df)
    X_test_x, X_test_y, _ = extract_engineered_features(test_df, train_ref=train_ref)

    pipe_x = clone(base_pipeline)
    pipe_y = clone(base_pipeline)

    t0 = time.perf_counter()
    pipe_x.fit(X_train_x, train_df["point_x"].values.astype(float))
    pipe_y.fit(X_train_y, train_df["point_y"].values.astype(float))
    train_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    pred_x = pipe_x.predict(X_test_x)
    pred_y = pipe_y.predict(X_test_y)
    latency_ms = _measure_single_latency_ms(pipe_x, pipe_y, X_test_x[0], X_test_y[0])

    metrics = _compute_metrics(
        true_x=test_df["point_x"].values.astype(float),
        pred_x=pred_x,
        true_y=test_df["point_y"].values.astype(float),
        pred_y=pred_y,
        targets=test_df["target_group"].values,
        include_points_map=True,
    )
    metrics["train_time_ms"] = train_time_ms
    metrics["inference_latency_ms"] = latency_ms
    return metrics


def _evaluate_lopo(df: pd.DataFrame, base_pipeline) -> Optional[Dict[str, Any]]:
    """Run Leave-One-Point-Out cross-validation across all unique calibration targets."""
    unique_points = df[["point_x", "point_y"]].drop_duplicates().values
    if len(unique_points) < 2:
        return None

    all_true_x, all_pred_x, all_true_y, all_pred_y, all_targets = [], [], [], [], []
    fold_train_times: List[float] = []
    latency_ms = 0.0

    for idx, (tx, ty) in enumerate(unique_points):
        test_mask = (df["point_x"] == tx) & (df["point_y"] == ty)
        train_df = df[~test_mask]
        test_df = df[test_mask]
        if train_df.empty or test_df.empty:
            continue

        X_train_x, X_train_y, train_ref = extract_engineered_features(train_df)
        X_test_x, X_test_y, _ = extract_engineered_features(test_df, train_ref=train_ref)

        pipe_x = clone(base_pipeline)
        pipe_y = clone(base_pipeline)

        t0 = time.perf_counter()
        pipe_x.fit(X_train_x, train_df["point_x"].values.astype(float))
        pipe_y.fit(X_train_y, train_df["point_y"].values.astype(float))
        fold_train_times.append((time.perf_counter() - t0) * 1000.0)

        p_x = pipe_x.predict(X_test_x)
        p_y = pipe_y.predict(X_test_y)

        if idx == 0:
            latency_ms = _measure_single_latency_ms(pipe_x, pipe_y, X_test_x[0], X_test_y[0])

        all_true_x.extend(test_df["point_x"].values.astype(float))
        all_pred_x.extend(p_x)
        all_true_y.extend(test_df["point_y"].values.astype(float))
        all_pred_y.extend(p_y)
        all_targets.extend(test_df["target_group"].values)

    if not all_true_x:
        return None

    metrics = _compute_metrics(
        true_x=np.asarray(all_true_x, dtype=float),
        pred_x=np.asarray(all_pred_x, dtype=float),
        true_y=np.asarray(all_true_y, dtype=float),
        pred_y=np.asarray(all_pred_y, dtype=float),
        targets=np.asarray(all_targets),
        include_points_map=True,
    )
    metrics["train_time_ms"] = round(float(np.mean(fold_train_times)), 2)
    metrics["inference_latency_ms"] = latency_ms
    return metrics


def _export_live_predictors(df: pd.DataFrame, models_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Fit linear/poly models on full calibration data and export weights for instant browser inference."""
    X_x, X_y, ref_stats = extract_engineered_features(df)
    y_x = df["point_x"].values.astype(float)
    y_y = df["point_y"].values.astype(float)
    mode = "norm_pose" if not ref_stats else "legacy_4iris"

    predictors: Dict[str, Any] = {}
    for name, spec in models_dict.items():
        if name.startswith("Support Vector") or name == "Random Forest Regressor":
            continue
        pipe_x = clone(spec["pipeline"])
        pipe_y = clone(spec["pipeline"])
        pipe_x.fit(X_x, y_x)
        pipe_y.fit(X_y, y_y)

        scaler_x = pipe_x.named_steps["standardscaler"]
        scaler_y = pipe_y.named_steps["standardscaler"]
        use_poly = "polynomialfeatures" in pipe_x.named_steps
        final_x = pipe_x.steps[-1][1]
        final_y = pipe_y.steps[-1][1]

        predictors[name] = {
            "mode": mode,
            "use_poly": use_poly,
            "ref_stats": ref_stats,
            "x": {
                "mean": [float(v) for v in scaler_x.mean_],
                "scale": [float(v) for v in scaler_x.scale_],
                "coef": [float(v) for v in np.ravel(final_x.coef_)],
                "intercept": float(final_x.intercept_),
            },
            "y": {
                "mean": [float(v) for v in scaler_y.mean_],
                "scale": [float(v) for v in scaler_y.scale_],
                "coef": [float(v) for v in np.ravel(final_y.coef_)],
                "intercept": float(final_y.intercept_),
            },
        }
    return predictors


def evaluate_all_models(
    csv_path: str,
    selected_model: str = "Linear Regression",
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate all 12 candidate regression models on a calibration CSV."""
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["left_iris_x", "left_iris_y", "right_iris_x", "right_iris_y", "point_x", "point_y"]).copy()
    df["target_group"] = [
        f"({int(round(r.point_x))},{int(round(r.point_y))})"
        for _, r in df.iterrows()
    ]

    unique_points = df[["point_x", "point_y"]].drop_duplicates()
    canonical_selected = resolve_model_name(selected_model)
    models_dict = build_comparison_models(seed=seed)

    results: List[Dict[str, Any]] = []
    for name, spec in models_dict.items():
        strat_metrics = _evaluate_stratified(df, spec["pipeline"], seed=seed)
        lopo_metrics = _evaluate_lopo(df, spec["pipeline"])
        results.append({
            "model_name": name,
            "family": spec["family"],
            "is_selected": name == canonical_selected,
            "params": spec["params"],
            "stratified_80_20": strat_metrics,
            "leave_one_point_out": lopo_metrics,
        })

    valid_lopo = [r for r in results if r["leave_one_point_out"] is not None]
    best_lopo = min(valid_lopo, key=lambda r: r["leave_one_point_out"]["mean_euclidean_error_px"])["model_name"] if valid_lopo else None
    best_stratified = min(results, key=lambda r: r["stratified_80_20"]["mean_euclidean_error_px"])["model_name"]

    screen_width = int(df["screen_width"].iloc[0]) if "screen_width" in df.columns and not df.empty else None
    screen_height = int(df["screen_height"].iloc[0]) if "screen_height" in df.columns and not df.empty else None

    targets_list = [
        {"x": int(round(row.point_x)), "y": int(round(row.point_y))}
        for _, row in unique_points.iterrows()
    ]

    return {
        "selected_model": canonical_selected,
        "requested_model": selected_model,
        "dataset": {
            "filename": os.path.basename(csv_path),
            "samples": int(len(df)),
            "targets_count": int(len(unique_points)),
            "screen_width": screen_width,
            "screen_height": screen_height,
            "targets": targets_list,
        },
        "summary": {
            "best_lopo_model": best_lopo,
            "best_stratified_model": best_stratified,
        },
        "models": results,
        "live_predictors": _export_live_predictors(df, models_dict),
    }
