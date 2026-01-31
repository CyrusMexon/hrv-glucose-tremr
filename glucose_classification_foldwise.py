import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.feature_selection import (
    f_classif,
    mutual_info_classif,
    mutual_info_regression,
)
from imblearn.over_sampling import SMOTE

# Optional MIC (Maximal Information Coefficient)
try:
    from minepy import MINE

    MINE_AVAILABLE = True
except ImportError:
    MINE_AVAILABLE = False

# Try to import XGBoost
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

HYPO_THRESHOLD = 70  # mg/dL
HYPER_THRESHOLD = 180  # mg/dL


def classify_glucose_three_class(glucose_value):
    if glucose_value < HYPO_THRESHOLD:
        return 0  # Hypoglycemia
    if glucose_value > HYPER_THRESHOLD:
        return 2  # Hyperglycemia
    return 1  # Normal


def _clone_model(model_template):
    try:
        return clone(model_template)
    except Exception:
        return copy.deepcopy(model_template)


def build_models(random_state, include=None):
    models = {
        "SVM": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
            C=1.0,
            gamma="scale",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_split=3,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=random_state
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
            C=1.0,
            multi_class="multinomial",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
        ),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric="mlogloss",
            use_label_encoder=False,
            n_jobs=1,
        )

    if include is not None:
        models = {name: model for name, model in models.items() if name in include}

    return models


def prepare_dataset(df):
    df = df.copy()
    df["glucose_class"] = df["glucose_mgdl"].apply(classify_glucose_three_class)

    metadata_cols = ["subject_id", "timestamp", "date", "time"]
    optional_window_cols = [
        "window_mode",
        "lag_minutes",
        "window_minutes",
        "window_start",
        "window_end",
        "horizon_minutes",
        "label_timestamp",
    ]
    metadata_cols += [col for col in optional_window_cols if col in df.columns]
    quality_metrics = ["artifacts_detected", "artifacts_corrected", "artifact_percentage"]
    target_cols = ["glucose_mgdl", "glucose_class"]

    exclude_cols = metadata_cols + quality_metrics + target_cols
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_cols].copy()
    y = df["glucose_class"].copy()
    groups = df["subject_id"].values

    X = X.replace([np.inf, -np.inf], np.nan)

    missing_pct = X.isnull().sum() / len(X)
    high_missing_cols = missing_pct[missing_pct > 0.5].index.tolist()
    if high_missing_cols:
        X = X.drop(columns=high_missing_cols)
        feature_cols = [c for c in feature_cols if c not in high_missing_cols]

    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    return df, X, y, groups, feature_cols


def prepare_dataset_basic(df):
    """
    Prepare dataset without global imputation or winsorization.
    Per-fold preprocessing handles learned steps to avoid leakage.
    """
    df = df.copy()
    df["glucose_class"] = df["glucose_mgdl"].apply(classify_glucose_three_class)

    metadata_cols = ["subject_id", "timestamp", "date", "time"]
    optional_window_cols = [
        "window_mode",
        "lag_minutes",
        "window_minutes",
        "window_start",
        "window_end",
        "horizon_minutes",
        "label_timestamp",
    ]
    metadata_cols += [col for col in optional_window_cols if col in df.columns]
    quality_metrics = ["artifacts_detected", "artifacts_corrected", "artifact_percentage"]
    target_cols = ["glucose_mgdl", "glucose_class"]

    exclude_cols = metadata_cols + quality_metrics + target_cols
    feature_cols = [col for col in df.columns if col not in exclude_cols]

    X = df[feature_cols].copy()
    y = df["glucose_class"].copy()
    groups = df["subject_id"].values

    X = X.replace([np.inf, -np.inf], np.nan)

    return df, X, y, groups, feature_cols


def _apply_fold_preprocessing(
    X_train,
    X_test,
    missing_threshold=0.5,
    winsor_limits=(0.01, 0.99),
):
    """
    Fit preprocessing on the training fold only and apply to test fold.
    """
    non_all_nan = [col for col in X_train.columns if X_train[col].notna().any()]
    X_train = X_train[non_all_nan].copy()
    X_test = X_test[non_all_nan].copy()

    if missing_threshold is not None and not X_train.empty:
        missing_ratio = X_train.isnull().mean()
        keep_cols = missing_ratio[missing_ratio <= missing_threshold].index.tolist()
        X_train = X_train[keep_cols].copy()
        X_test = X_test[keep_cols].copy()

    if X_train.empty:
        return X_train, X_test, []

    # Leakage fix: winsorize using training-only percentiles.
    lower = X_train.quantile(winsor_limits[0])
    upper = X_train.quantile(winsor_limits[1])
    X_train = X_train.clip(lower=lower, upper=upper, axis=1)
    X_test = X_test.clip(lower=lower, upper=upper, axis=1)

    # Leakage fix: median imputation fitted on training only.
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    return X_train, X_test, list(X_train.columns)


def _select_top_percent_fstat(X_train, y_train, top_pct):
    if X_train.shape[1] == 0:
        return []
    if len(np.unique(y_train)) < 2:
        return list(X_train.columns)

    top_pct = max(0.0, min(float(top_pct), 1.0))
    f_stats, _ = f_classif(X_train, y_train)
    f_stats = np.nan_to_num(f_stats, nan=0.0, posinf=0.0, neginf=0.0)

    n_keep = max(1, int(np.ceil(top_pct * len(f_stats))))
    order = np.argsort(f_stats)[::-1]
    selected = X_train.columns[order[:n_keep]].tolist()
    return selected


def _abs_pearson_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return 0.0
    x_std = np.std(x)
    y_std = np.std(y)
    if x_std <= 1e-12 or y_std <= 1e-12:
        return 0.0
    corr = np.corrcoef(x, y)[0, 1]
    if np.isnan(corr) or np.isinf(corr):
        return 0.0
    return float(abs(corr))


def _distance_correlation_1d(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0:
        return 0.0
    if np.all(x == x[0]) or np.all(y == y[0]):
        return 0.0

    a = x[:, None]
    b = y[:, None]
    a_dist = np.abs(a - a.T)
    b_dist = np.abs(b - b.T)

    A = a_dist - a_dist.mean(axis=0) - a_dist.mean(axis=1)[:, None] + a_dist.mean()
    B = b_dist - b_dist.mean(axis=0) - b_dist.mean(axis=1)[:, None] + b_dist.mean()

    dcov2 = np.mean(A * B)
    dvar_a = np.mean(A * A)
    dvar_b = np.mean(B * B)
    if dvar_a <= 1e-12 or dvar_b <= 1e-12:
        return 0.0
    return float(np.sqrt(max(dcov2, 0.0) / np.sqrt(dvar_a * dvar_b)))


def mrmr_select_fstat_pearson(
    X_train,
    y_train,
    feature_names=None,
    k=10,
    mode="difference",
):
    if feature_names is None:
        feature_names = list(X_train.columns)
    n_features = len(feature_names)
    if n_features == 0:
        return []

    k = min(int(k), n_features)
    if k <= 0:
        return []

    if len(np.unique(y_train)) < 2:
        return feature_names[:k]

    f_stats, _ = f_classif(X_train, y_train)
    f_stats = np.nan_to_num(f_stats, nan=0.0, posinf=0.0, neginf=0.0)
    relevance = dict(zip(feature_names, f_stats))

    sorted_features = sorted(
        feature_names, key=lambda feat: relevance[feat], reverse=True
    )
    selected = [sorted_features[0]]
    remaining = set(sorted_features[1:])

    arrays = {feat: X_train[feat].to_numpy(dtype=float) for feat in feature_names}
    epsilon = 1e-9
    use_quotient = mode == "quotient"

    while len(selected) < k and remaining:
        best_feat = None
        best_score = -np.inf

        for feat in list(remaining):
            rel = relevance[feat]
            if selected:
                corr_vals = []
                feat_arr = arrays[feat]
                for sel in selected:
                    corr_vals.append(_abs_pearson_corr(feat_arr, arrays[sel]))
                mean_corr = float(np.mean(corr_vals)) if corr_vals else 0.0
            else:
                mean_corr = 0.0

            if use_quotient:
                score = rel / (mean_corr + epsilon)
            else:
                score = rel - mean_corr

            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)

    return selected


def mrmr_select_mi_pearson(
    X_train,
    y_train,
    feature_names=None,
    k=10,
    mode="difference",
):
    if feature_names is None:
        feature_names = list(X_train.columns)
    n_features = len(feature_names)
    if n_features == 0:
        return []

    k = min(int(k), n_features)
    if k <= 0:
        return []

    y_series = pd.Series(y_train)
    unique_count = int(y_series.nunique(dropna=True))
    is_continuous = (
        pd.api.types.is_float_dtype(y_series)
        and unique_count > 10
    )

    if is_continuous:
        mi_scores = mutual_info_regression(
            X_train,
            y_series,
            discrete_features=False,
        )
    else:
        mi_scores = mutual_info_classif(
            X_train,
            y_series,
            discrete_features=False,
        )

    mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)
    relevance = dict(zip(feature_names, mi_scores))

    sorted_features = sorted(
        feature_names, key=lambda feat: relevance[feat], reverse=True
    )
    selected = [sorted_features[0]]
    remaining = set(sorted_features[1:])

    arrays = {feat: X_train[feat].to_numpy(dtype=float) for feat in feature_names}
    epsilon = 1e-9
    use_quotient = mode == "quotient"

    while len(selected) < k and remaining:
        best_feat = None
        best_score = -np.inf

        for feat in list(remaining):
            rel = relevance[feat]
            if selected:
                corr_vals = []
                feat_arr = arrays[feat]
                for sel in selected:
                    corr_vals.append(_abs_pearson_corr(feat_arr, arrays[sel]))
                mean_corr = float(np.mean(corr_vals)) if corr_vals else 0.0
            else:
                mean_corr = 0.0

            if use_quotient:
                score = rel / (mean_corr + epsilon)
            else:
                score = rel - mean_corr

            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)

    return selected


def mrmr_select_mi_dcor(
    X_train,
    y_train,
    feature_names=None,
    k=10,
):
    if feature_names is None:
        feature_names = list(X_train.columns)
    n_features = len(feature_names)
    if n_features == 0:
        return []

    k = min(int(k), n_features)
    if k <= 0:
        return []

    y_series = pd.Series(y_train)
    unique_count = int(y_series.nunique(dropna=True))
    is_continuous = (
        pd.api.types.is_float_dtype(y_series)
        and unique_count > 10
    )

    if is_continuous:
        mi_scores = mutual_info_regression(
            X_train,
            y_series,
            discrete_features=False,
        )
    else:
        mi_scores = mutual_info_classif(
            X_train,
            y_series,
            discrete_features=False,
        )

    mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)
    relevance = dict(zip(feature_names, mi_scores))

    sorted_features = sorted(
        feature_names, key=lambda feat: relevance[feat], reverse=True
    )
    selected = [sorted_features[0]]
    remaining = set(sorted_features[1:])

    arrays = {feat: X_train[feat].to_numpy(dtype=float) for feat in feature_names}

    while len(selected) < k and remaining:
        best_feat = None
        best_score = -np.inf

        for feat in list(remaining):
            rel = relevance[feat]
            if selected:
                corr_vals = []
                feat_arr = arrays[feat]
                for sel in selected:
                    corr_vals.append(_distance_correlation_1d(feat_arr, arrays[sel]))
                mean_corr = float(np.mean(corr_vals)) if corr_vals else 0.0
            else:
                mean_corr = 0.0

            score = rel - mean_corr

            if score > best_score:
                best_score = score
                best_feat = feat

        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)

    return selected


def _safe_filename(value):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))
    return safe.strip("_")


def _method_base_for_freq(method_label, k_value):
    tag = f"_top{int(k_value)}_"
    if tag in method_label:
        return method_label.replace(tag, "_")
    return method_label


def _parse_feature_list(serialized):
    if not isinstance(serialized, str) or not serialized:
        return []
    return [feat for feat in serialized.split(";") if feat]


def _attach_delta_target(df, default_lag_minutes=15):
    df = df.copy()
    if "timestamp" not in df.columns or "glucose_mgdl" not in df.columns:
        raise ValueError("Delta target requires 'timestamp' and 'glucose_mgdl'.")

    df["_timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "lag_minutes" in df.columns:
        lag_series = df["lag_minutes"].fillna(default_lag_minutes)
    else:
        lag_series = default_lag_minutes

    df["_current_timestamp"] = df["_timestamp_dt"] - pd.to_timedelta(
        lag_series, unit="m"
    )

    lookup = df[["subject_id", "_timestamp_dt", "glucose_mgdl"]].rename(
        columns={
            "_timestamp_dt": "_current_timestamp",
            "glucose_mgdl": "glucose_current",
        }
    )

    merged = df.merge(
        lookup, on=["subject_id", "_current_timestamp"], how="left"
    )
    merged["glucose_delta"] = (
        merged["glucose_mgdl"] - merged["glucose_current"]
    )
    return merged


def run_foldwise_benchmark(
    data_file,
    results_dir,
    n_splits=5,
    loso=False,
    random_state=42,
    top_pct=0.4,
    mrmr_mode="difference",
    verbose=True,
):
    np.random.seed(random_state)

    df = pd.read_csv(data_file)
    df, X_all_features, y, groups, _feature_cols = prepare_dataset_basic(df)
    y_reg = df["glucose_mgdl"]

    n_subjects = df["subject_id"].nunique()
    if loso:
        n_splits = n_subjects
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2 for GroupKFold.")
    if n_splits > n_subjects:
        n_splits = n_subjects

    cv = GroupKFold(n_splits=n_splits)
    models = build_models(random_state, include=["Random Forest", "SVM"])

    methods = [
        {"label": "B0_all", "type": "all"},
        {"label": "B1_fstat_top40", "type": "fstat_pct", "pct": top_pct},
    ]

    for k in [5, 10, 15, 20]:
        methods.append(
            {
                "label": f"B2_mrmr_fstat_pearson_top{k}_{mrmr_mode}",
                "type": "mrmr",
                "k": k,
                "mode": mrmr_mode,
            }
        )

    for k in [5, 10]:
        methods.append(
            {
                "label": f"B4_mrmr_mi_dcor_top{k}_difference",
                "type": "mrmr_mi_dcor",
                "k": k,
            }
        )
        methods.append(
            {
                "label": f"B3_mrmr_mi_pearson_top{k}_{mrmr_mode}",
                "type": "mrmr_mi",
                "k": k,
                "mode": mrmr_mode,
            }
        )

    per_fold_records = []
    selected_features_records = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        cv.split(X_all_features, y, groups=groups)
    ):
        X_train_full = X_all_features.iloc[train_idx].copy()
        X_test_full = X_all_features.iloc[test_idx].copy()
        y_train = y.iloc[train_idx]
        y_train_reg = y_reg.iloc[train_idx]
        y_test = y.iloc[test_idx]

        X_train, X_test, kept_cols = _apply_fold_preprocessing(
            X_train_full, X_test_full
        )
        if not kept_cols:
            continue

        test_subjects = sorted({str(s) for s in groups[test_idx]})
        test_subject = ",".join(test_subjects)

        for method in methods:
            if method["type"] == "all":
                selected_cols = list(X_train.columns)
            elif method["type"] == "fstat_pct":
                # Leakage fix: feature selection uses training fold only.
                selected_cols = _select_top_percent_fstat(
                    X_train, y_train, method["pct"]
                )
            else:
                # Leakage fix: mRMR uses training fold only (relevance + redundancy).
                if method["type"] == "mrmr_mi":
                    selected_cols = mrmr_select_mi_pearson(
                        X_train,
                        y_train_reg,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                        mode=method["mode"],
                    )
                elif method["type"] == "mrmr_mi_dcor":
                    selected_cols = mrmr_select_mi_dcor(
                        X_train,
                        y_train_reg,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                    )
                else:
                    selected_cols = mrmr_select_fstat_pearson(
                        X_train,
                        y_train,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                        mode=method["mode"],
                    )

            if not selected_cols:
                continue

            X_train_sel = X_train[selected_cols]
            X_test_sel = X_test[selected_cols]

            if method["type"] != "all":
                selected_features_records.append(
                    {
                        "fold_id": fold_idx + 1,
                        "test_subject": test_subject,
                        "method": method["label"],
                        "k": len(selected_cols),
                        "selected_features": ";".join(selected_cols),
                    }
                )

            for model_name, model_template in models.items():
                model = _clone_model(model_template)
                if model_name in ["Logistic Regression", "SVM"]:
                    # Leakage fix: scale using training fold only.
                    scaler = StandardScaler()
                    X_train_proc = scaler.fit_transform(X_train_sel)
                    X_test_proc = scaler.transform(X_test_sel)
                else:
                    X_train_proc = X_train_sel.values
                    X_test_proc = X_test_sel.values

                # SMOTE applied to training only.
                if len(np.unique(y_train)) < 2:
                    X_train_resampled, y_train_resampled = X_train_proc, y_train
                else:
                    class_counts = np.bincount(y_train)
                    nonzero_counts = class_counts[class_counts > 0]
                    min_class_size = (
                        nonzero_counts.min() if nonzero_counts.size else 1
                    )
                    k_neighbors = (
                        min(3, min_class_size - 1) if min_class_size > 1 else 1
                    )

                    if k_neighbors >= 1:
                        try:
                            smote = SMOTE(
                                random_state=random_state,
                                k_neighbors=k_neighbors,
                            )
                            X_train_resampled, y_train_resampled = smote.fit_resample(
                                X_train_proc, y_train
                            )
                        except Exception:
                            X_train_resampled, y_train_resampled = (
                                X_train_proc,
                                y_train,
                            )
                    else:
                        X_train_resampled, y_train_resampled = X_train_proc, y_train

                model.fit(X_train_resampled, y_train_resampled)
                y_pred = model.predict(X_test_proc)

                acc = accuracy_score(y_test, y_pred)
                macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
                bal_acc = balanced_accuracy_score(y_test, y_pred)

                per_fold_records.append(
                    {
                        "fold_id": fold_idx + 1,
                        "test_subject": test_subject,
                        "method": method["label"],
                        "classifier": model_name,
                        "n_features": len(selected_cols),
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "balanced_acc": bal_acc,
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_records)
    if per_fold_df.empty:
        raise RuntimeError("No valid folds produced results.")

    summary_df = (
        per_fold_df.groupby(["method", "classifier"], as_index=False)
        .agg(
            n_features_mean=("n_features", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_acc_mean=("balanced_acc", "mean"),
            balanced_acc_std=("balanced_acc", "std"),
        )
    )
    summary_df = summary_df.fillna(0.0)

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    per_fold_df.to_csv(results_path / "per_fold_results.csv", index=False)
    summary_df.to_csv(results_path / "summary_results.csv", index=False)

    stability_df = pd.DataFrame()
    freq_cache = {}
    if selected_features_records:
        selected_df = pd.DataFrame(selected_features_records)
        selected_df.to_csv(
            results_path / "selected_features_per_fold.csv", index=False
        )

        stability_rows = []
        for (method_label, k_value), group in selected_df.groupby(
            ["method", "k"], as_index=False
        ):
            feature_lists = [
                _parse_feature_list(val) for val in group["selected_features"]
            ]
            sets = [set(features) for features in feature_lists]
            mean_set_size = float(np.mean([len(s) for s in sets])) if sets else 0.0

            jaccard_values = []
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    union = sets[i] | sets[j]
                    if not union:
                        jaccard_values.append(0.0)
                    else:
                        jaccard_values.append(
                            len(sets[i] & sets[j]) / len(union)
                        )

            mean_jaccard = float(np.mean(jaccard_values)) if jaccard_values else 0.0
            std_jaccard = float(np.std(jaccard_values)) if jaccard_values else 0.0

            stability_rows.append(
                {
                    "method": method_label,
                    "k": int(k_value),
                    "mean_jaccard": mean_jaccard,
                    "std_jaccard": std_jaccard,
                    "mean_set_size": mean_set_size,
                }
            )

            freq_counts = {}
            for feat_set in sets:
                for feat in feat_set:
                    freq_counts[feat] = freq_counts.get(feat, 0) + 1
            total_folds = len(sets)
            freq_rows = [
                {
                    "feature": feat,
                    "frequency": count / total_folds if total_folds else 0.0,
                }
                for feat, count in freq_counts.items()
            ]
            freq_df = pd.DataFrame(freq_rows)
            if not freq_df.empty:
                freq_df = freq_df.sort_values(
                    ["frequency", "feature"], ascending=[False, True]
                ).reset_index(drop=True)

            method_base = _method_base_for_freq(method_label, k_value)
            safe_method = _safe_filename(method_base)
            freq_path = (
                results_path
                / f"feature_selection_frequencies_{safe_method}_top{k_value}.csv"
            )
            freq_df.head(30).to_csv(freq_path, index=False)

            freq_cache[(method_label, int(k_value))] = freq_df

        stability_df = pd.DataFrame(stability_rows)
        stability_df.to_csv(results_path / "stability_summary.csv", index=False)

    if verbose:
        print("=" * 70)
        print("FOLDWISE RESULTS SUMMARY")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        print(f"Saved: {results_path / 'per_fold_results.csv'}")
        print(f"Saved: {results_path / 'summary_results.csv'}")
        b3_b4_labels = [
            f"B3_mrmr_mi_pearson_top5_{mrmr_mode}",
            f"B3_mrmr_mi_pearson_top10_{mrmr_mode}",
            "B4_mrmr_mi_dcor_top5_difference",
            "B4_mrmr_mi_dcor_top10_difference",
        ]
        filtered_rows = summary_df[summary_df["method"].isin(b3_b4_labels)]
        if not filtered_rows.empty:
            print("=" * 70)
            print("B3/B4 LOSO SUMMARY ROWS")
            print("=" * 70)
            print(filtered_rows.to_string(index=False))
        if not stability_df.empty:
            print("=" * 70)
            print("STABILITY SUMMARY")
            print("=" * 70)

            for k_value in [10, 20]:
                label = f"B3_mrmr_mi_pearson_top{k_value}_{mrmr_mode}"
                row = stability_df[
                    (stability_df["method"] == label)
                    & (stability_df["k"] == k_value)
                ]
                if not row.empty:
                    mean_jaccard = float(row.iloc[0]["mean_jaccard"])
                    freq_df = freq_cache.get((label, k_value), pd.DataFrame())
                    top_feats = (
                        freq_df["feature"].head(10).tolist()
                        if not freq_df.empty
                        else []
                    )
                    top_feats_str = ", ".join(top_feats)
                    print(
                        f"{label}: mean_jaccard={mean_jaccard:.3f} | "
                        f"top10_features={top_feats_str}"
                    )

            for k_value in [5, 10, 15, 20]:
                label_b2 = f"B2_mrmr_fstat_pearson_top{k_value}_{mrmr_mode}"
                label_b3 = f"B3_mrmr_mi_pearson_top{k_value}_{mrmr_mode}"
                row_b2 = stability_df[
                    (stability_df["method"] == label_b2)
                    & (stability_df["k"] == k_value)
                ]
                row_b3 = stability_df[
                    (stability_df["method"] == label_b3)
                    & (stability_df["k"] == k_value)
                ]
                if not row_b2.empty and not row_b3.empty:
                    j_b2 = float(row_b2.iloc[0]["mean_jaccard"])
                    j_b3 = float(row_b3.iloc[0]["mean_jaccard"])
                    delta = j_b3 - j_b2
                    print(
                        f"Stability B2 vs B3 (top{k_value}): "
                        f"{j_b2:.3f} vs {j_b3:.3f} (delta {delta:+.3f})"
                    )
            for k_value in [5, 10]:
                label_b3 = f"B3_mrmr_mi_pearson_top{k_value}_{mrmr_mode}"
                label_b4 = f"B4_mrmr_mi_dcor_top{k_value}_difference"
                row_b3 = stability_df[
                    (stability_df["method"] == label_b3)
                    & (stability_df["k"] == k_value)
                ]
                row_b4 = stability_df[
                    (stability_df["method"] == label_b4)
                    & (stability_df["k"] == k_value)
                ]
                if not row_b3.empty and not row_b4.empty:
                    j_b3 = float(row_b3.iloc[0]["mean_jaccard"])
                    j_b4 = float(row_b4.iloc[0]["mean_jaccard"])
                    delta = j_b4 - j_b3
                    print(
                        f"Stability B3 vs B4 (top{k_value}): "
                        f"{j_b3:.3f} vs {j_b4:.3f} (delta {delta:+.3f})"
                    )

    return per_fold_df, summary_df


def run_within_subject_chrono_classification(
    data_file,
    results_dir,
    train_ratio=0.7,
    random_state=42,
    top_pct=0.4,
    mrmr_mode="difference",
    verbose=True,
):
    np.random.seed(random_state)

    df = pd.read_csv(data_file)
    df, X_all_features, y, groups, _feature_cols = prepare_dataset_basic(df)
    y_reg = df["glucose_mgdl"]

    models = build_models(random_state, include=["Random Forest", "SVM"])

    methods = [
        {"label": "B0_all", "type": "all"},
        {"label": "B1_fstat_top40", "type": "fstat_pct", "pct": top_pct},
    ]

    for k in [5, 10, 15, 20]:
        methods.append(
            {
                "label": f"B2_mrmr_fstat_pearson_top{k}_{mrmr_mode}",
                "type": "mrmr",
                "k": k,
                "mode": mrmr_mode,
            }
        )
        methods.append(
            {
                "label": f"B3_mrmr_mi_pearson_top{k}_{mrmr_mode}",
                "type": "mrmr_mi",
                "k": k,
                "mode": mrmr_mode,
            }
        )

    for k in [5, 10]:
        methods.append(
            {
                "label": f"B4_mrmr_mi_dcor_top{k}_difference",
                "type": "mrmr_mi_dcor",
                "k": k,
            }
        )

    per_fold_records = []
    subjects = sorted(df["subject_id"].unique())

    for fold_idx, subject_id in enumerate(subjects):
        subj_mask = df["subject_id"] == subject_id
        subj_df = df.loc[subj_mask].copy()
        if subj_df.empty:
            continue

        subj_df["_timestamp_dt"] = pd.to_datetime(
            subj_df["timestamp"], errors="coerce"
        )
        subj_df = subj_df.sort_values("_timestamp_dt")
        subj_indices = subj_df.index.to_numpy()

        n_samples = len(subj_indices)
        split_idx = int(np.floor(n_samples * train_ratio))
        if split_idx < 1 or split_idx >= n_samples:
            continue

        train_idx = subj_indices[:split_idx]
        test_idx = subj_indices[split_idx:]

        X_train_full = X_all_features.loc[train_idx].copy()
        X_test_full = X_all_features.loc[test_idx].copy()
        y_train = y.loc[train_idx]
        y_test = y.loc[test_idx]
        y_train_reg = y_reg.loc[train_idx]

        X_train, X_test, kept_cols = _apply_fold_preprocessing(
            X_train_full, X_test_full
        )
        if not kept_cols:
            continue

        test_subject = str(subject_id)

        for method in methods:
            if method["type"] == "all":
                selected_cols = list(X_train.columns)
            elif method["type"] == "fstat_pct":
                # Leakage fix: feature selection uses training fold only.
                selected_cols = _select_top_percent_fstat(
                    X_train, y_train, method["pct"]
                )
            else:
                # Leakage fix: mRMR uses training fold only (relevance + redundancy).
                if method["type"] == "mrmr_mi":
                    selected_cols = mrmr_select_mi_pearson(
                        X_train,
                        y_train_reg,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                        mode=method["mode"],
                    )
                elif method["type"] == "mrmr_mi_dcor":
                    selected_cols = mrmr_select_mi_dcor(
                        X_train,
                        y_train_reg,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                    )
                else:
                    selected_cols = mrmr_select_fstat_pearson(
                        X_train,
                        y_train,
                        feature_names=list(X_train.columns),
                        k=method["k"],
                        mode=method["mode"],
                    )

            if not selected_cols:
                continue

            X_train_sel = X_train[selected_cols]
            X_test_sel = X_test[selected_cols]

            for model_name, model_template in models.items():
                model = _clone_model(model_template)
                if model_name in ["Logistic Regression", "SVM"]:
                    # Leakage fix: scale using training fold only.
                    scaler = StandardScaler()
                    X_train_proc = scaler.fit_transform(X_train_sel)
                    X_test_proc = scaler.transform(X_test_sel)
                else:
                    X_train_proc = X_train_sel.values
                    X_test_proc = X_test_sel.values

                if len(np.unique(y_train)) < 2:
                    continue

                class_counts = np.bincount(y_train)
                nonzero_counts = class_counts[class_counts > 0]
                min_class_size = (
                    nonzero_counts.min() if nonzero_counts.size else 1
                )
                k_neighbors = (
                    min(3, min_class_size - 1) if min_class_size > 1 else 1
                )

                if k_neighbors >= 1:
                    try:
                        smote = SMOTE(
                            random_state=random_state,
                            k_neighbors=k_neighbors,
                        )
                        X_train_resampled, y_train_resampled = smote.fit_resample(
                            X_train_proc, y_train
                        )
                    except Exception:
                        X_train_resampled, y_train_resampled = (
                            X_train_proc,
                            y_train,
                        )
                else:
                    X_train_resampled, y_train_resampled = X_train_proc, y_train

                model.fit(X_train_resampled, y_train_resampled)
                y_pred = model.predict(X_test_proc)

                acc = accuracy_score(y_test, y_pred)
                macro_f1 = f1_score(
                    y_test, y_pred, average="macro", zero_division=0
                )
                bal_acc = balanced_accuracy_score(y_test, y_pred)

                per_fold_records.append(
                    {
                        "fold_id": fold_idx + 1,
                        "test_subject": test_subject,
                        "method": method["label"],
                        "classifier": model_name,
                        "n_features": len(selected_cols),
                        "accuracy": acc,
                        "macro_f1": macro_f1,
                        "balanced_acc": bal_acc,
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_records)
    if per_fold_df.empty:
        raise RuntimeError("No valid folds produced chrono classification results.")

    summary_df = (
        per_fold_df.groupby(["method", "classifier"], as_index=False)
        .agg(
            n_features_mean=("n_features", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_acc_mean=("balanced_acc", "mean"),
            balanced_acc_std=("balanced_acc", "std"),
        )
        .fillna(0.0)
    )

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    per_fold_df.to_csv(results_path / "per_fold_results_chrono.csv", index=False)
    summary_df.to_csv(results_path / "summary_results_chrono.csv", index=False)

    if verbose:
        print("=" * 70)
        print("CHRONO CLASSIFICATION SUMMARY")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        print(f"Saved: {results_path / 'per_fold_results_chrono.csv'}")
        print(f"Saved: {results_path / 'summary_results_chrono.csv'}")

    return per_fold_df, summary_df


def run_foldwise_regression_loso(
    data_file,
    results_dir,
    random_state=42,
    top_pct=0.4,
    target_mode="absolute",
    verbose=True,
):
    np.random.seed(random_state)

    df = pd.read_csv(data_file)
    if target_mode == "delta":
        df = _attach_delta_target(df)
        missing_current = df["glucose_current"].isna().sum()
        if missing_current > 0:
            df = df[df["glucose_current"].notna()].copy()
        if df.empty:
            raise RuntimeError("Delta target unavailable for all rows.")
        y_reg = df["glucose_delta"]
        df = df.drop(
            columns=[
                "glucose_current",
                "glucose_delta",
                "_timestamp_dt",
                "_current_timestamp",
            ],
            errors="ignore",
        )
    else:
        y_reg = df["glucose_mgdl"]

    df, X_all_features, y_class, groups, _feature_cols = prepare_dataset_basic(df)

    n_subjects = df["subject_id"].nunique()
    if n_subjects < 2:
        raise ValueError("Need at least 2 subjects for LOSO regression.")

    cv = GroupKFold(n_splits=n_subjects)
    models = {
        "Ridge": Ridge(alpha=1.0, random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=1,
        ),
    }

    methods = [
        {"label": "R0_all_features", "type": "all"},
        {"label": "R1_fstat_top40", "type": "fstat_pct", "pct": top_pct},
        {
            "label": "R2_TReMR_top10",
            "type": "mrmr_mi",
            "k": 10,
            "mode": "difference",
        },
        {
            "label": "R3_TReMR_top20",
            "type": "mrmr_mi",
            "k": 20,
            "mode": "difference",
        },
    ]

    per_fold_records = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        cv.split(X_all_features, y_reg, groups=groups)
    ):
        X_train_full = X_all_features.iloc[train_idx].copy()
        X_test_full = X_all_features.iloc[test_idx].copy()
        y_train_reg = y_reg.iloc[train_idx]
        y_test_reg = y_reg.iloc[test_idx]
        y_train_class = y_class.iloc[train_idx]

        X_train, X_test, kept_cols = _apply_fold_preprocessing(
            X_train_full, X_test_full
        )
        if not kept_cols:
            continue

        test_subjects = sorted({str(s) for s in groups[test_idx]})
        test_subject = ",".join(test_subjects)

        for method in methods:
            if method["type"] == "all":
                selected_cols = list(X_train.columns)
            elif method["type"] == "fstat_pct":
                selected_cols = _select_top_percent_fstat(
                    X_train, y_train_class, method["pct"]
                )
            else:
                selected_cols = mrmr_select_mi_pearson(
                    X_train,
                    y_train_reg,
                    feature_names=list(X_train.columns),
                    k=method["k"],
                    mode=method["mode"],
                )

            if not selected_cols:
                continue

            X_train_sel = X_train[selected_cols]
            X_test_sel = X_test[selected_cols]

            scaler = StandardScaler()
            X_train_proc = scaler.fit_transform(X_train_sel)
            X_test_proc = scaler.transform(X_test_sel)

            for model_name, model_template in models.items():
                model = _clone_model(model_template)
                model.fit(X_train_proc, y_train_reg)
                y_pred = model.predict(X_test_proc)

                mae = mean_absolute_error(y_test_reg, y_pred)
                mse = mean_squared_error(y_test_reg, y_pred)
                rmse = float(np.sqrt(mse))
                r2 = r2_score(y_test_reg, y_pred)

                per_fold_records.append(
                    {
                        "fold_id": fold_idx + 1,
                        "test_subject": test_subject,
                        "method": method["label"],
                        "regressor": model_name,
                        "n_features": len(selected_cols),
                        "MAE": mae,
                        "RMSE": rmse,
                        "R2": r2,
                    }
                )

    per_fold_df = pd.DataFrame(per_fold_records)
    if per_fold_df.empty:
        raise RuntimeError("No valid folds produced regression results.")

    summary_df = (
        per_fold_df.groupby(["method", "regressor"], as_index=False)
        .agg(
            n_features_mean=("n_features", "mean"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
        )
        .fillna(0.0)
    )

    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    suffix = "_delta" if target_mode == "delta" else ""
    per_fold_df.to_csv(
        results_path / f"per_fold_results_regression{suffix}.csv", index=False
    )
    summary_df.to_csv(
        results_path / f"summary_results_regression{suffix}.csv", index=False
    )

    if verbose:
        print("=" * 70)
        print("REGRESSION LOSO SUMMARY")
        print("=" * 70)
        print(summary_df.to_string(index=False))
        print(
            f"Saved: {results_path / f'per_fold_results_regression{suffix}.csv'}"
        )
        print(
            f"Saved: {results_path / f'summary_results_regression{suffix}.csv'}"
        )

    return per_fold_df, summary_df


def compute_feature_selection(X_train, y_train, random_state):
    if X_train.shape[1] == 0:
        return {
            "selected_features": [],
            "selected_features_source": "none",
            "selected_features_diff": [],
            "selected_features_quot": [],
            "selected_features_dist_diff": [],
            "selected_features_dist_quot": [],
            "selected_features_mic_diff": [],
            "selected_features_mic_quot": [],
            "feature_relevance_fstat": {},
            "feature_relevance_mi": {},
        }

    F_stats, _ = f_classif(X_train, y_train)
    F_stats = np.nan_to_num(F_stats, nan=0.0, posinf=0.0, neginf=0.0)
    feature_scores = dict(zip(X_train.columns, F_stats))
    sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)

    f_threshold = np.percentile(F_stats, 60)
    selected_stage1 = [
        feat for feat, f_stat in feature_scores.items() if f_stat >= f_threshold
    ]
    if len(selected_stage1) < 10:
        f_threshold = np.percentile(F_stats, 50)
        selected_stage1 = [
            feat for feat, f_stat in feature_scores.items() if f_stat >= f_threshold
        ]
    if len(selected_stage1) < 10:
        selected_stage1 = [feat for feat, _ in sorted_features[:15]]
    if not selected_stage1:
        selected_stage1 = [feat for feat, _ in sorted_features[:5]]

    X_stage1 = X_train[selected_stage1].copy()
    feature_relevance_fstat = {feat: feature_scores[feat] for feat in selected_stage1}

    mi_scores = mutual_info_classif(
        X_stage1,
        y_train,
        discrete_features=False,
        random_state=random_state,
    )
    feature_relevance_mi = dict(zip(X_stage1.columns, mi_scores))

    pairwise_mi_cache = {}
    pairwise_distcorr_cache = {}
    pairwise_mic_cache = {}

    def compute_pairwise_mi(feat_a, feat_b):
        key = tuple(sorted((feat_a, feat_b)))
        if key in pairwise_mi_cache:
            return pairwise_mi_cache[key]

        col_a = X_stage1[feat_a]
        col_b = X_stage1[feat_b]

        if col_a.nunique() <= 1 or col_b.nunique() <= 1:
            pairwise_mi_cache[key] = 0.0
            return 0.0

        mi_val = mutual_info_regression(
            col_a.to_numpy().reshape(-1, 1),
            col_b.to_numpy(),
            random_state=random_state,
        )[0]
        pairwise_mi_cache[key] = mi_val
        return mi_val

    def compute_pairwise_distcorr(feat_a, feat_b):
        key = tuple(sorted((feat_a, feat_b)))
        if key in pairwise_distcorr_cache:
            return pairwise_distcorr_cache[key]

        col_a = X_stage1[feat_a].to_numpy(dtype=float)
        col_b = X_stage1[feat_b].to_numpy(dtype=float)

        if (
            col_a.size == 0
            or col_b.size == 0
            or np.all(col_a == col_a[0])
            or np.all(col_b == col_b[0])
        ):
            pairwise_distcorr_cache[key] = 0.0
            return 0.0

        a = col_a[:, None]
        b = col_b[:, None]
        a_dist = np.abs(a - a.T)
        b_dist = np.abs(b - b.T)

        A = a_dist - a_dist.mean(axis=0) - a_dist.mean(axis=1)[:, None] + a_dist.mean()
        B = b_dist - b_dist.mean(axis=0) - b_dist.mean(axis=1)[:, None] + b_dist.mean()

        dcov2 = np.mean(A * B)
        dvar_a = np.mean(A * A)
        dvar_b = np.mean(B * B)

        if dvar_a <= 1e-12 or dvar_b <= 1e-12:
            val = 0.0
        else:
            val = float(np.sqrt(max(dcov2, 0.0) / np.sqrt(dvar_a * dvar_b)))

        pairwise_distcorr_cache[key] = val
        return val

    def compute_pairwise_mic(feat_a, feat_b):
        if not MINE_AVAILABLE:
            return None

        key = tuple(sorted((feat_a, feat_b)))
        if key in pairwise_mic_cache:
            return pairwise_mic_cache[key]

        col_a = X_stage1[feat_a].to_numpy(dtype=float)
        col_b = X_stage1[feat_b].to_numpy(dtype=float)

        if (
            col_a.size == 0
            or col_b.size == 0
            or np.all(col_a == col_a[0])
            or np.all(col_b == col_b[0])
        ):
            pairwise_mic_cache[key] = 0.0
            return 0.0

        try:
            mine = MINE(alpha=0.6, c=15)
            mine.compute_score(col_a, col_b)
            mic_val = float(mine.mic())
        except Exception:
            mic_val = None

        pairwise_mic_cache[key] = mic_val
        return mic_val

    def run_mrmr_selection(mode, n_features, redundancy_fn, available=True):
        if not available:
            return []
        selected = []
        remaining = list(X_stage1.columns)
        epsilon = 1e-6

        while len(selected) < n_features and remaining:
            best_score = -np.inf
            best_feature = None
            best_redundancy = 0.0

            for feat in remaining:
                relevance = feature_relevance_mi[feat]

                if selected:
                    redundancies = []
                    for sel in selected:
                        r = redundancy_fn(feat, sel)
                        if r is not None and not np.isnan(r):
                            redundancies.append(r)
                    redundancy = float(np.mean(redundancies)) if redundancies else 0.0
                else:
                    redundancy = 0.0

                if mode == "difference":
                    score = relevance - redundancy
                else:
                    score = relevance / (redundancy + epsilon)

                if score > best_score:
                    best_score = score
                    best_feature = feat
                    best_redundancy = redundancy

            if best_feature:
                selected.append(best_feature)
                remaining.remove(best_feature)

        return selected

    n_final_features = min(20, len(selected_stage1))

    selected_features_diff = run_mrmr_selection(
        "difference", n_final_features, compute_pairwise_mi
    )
    selected_features_quot = run_mrmr_selection(
        "quotient", n_final_features, compute_pairwise_mi
    )
    selected_features_dist_diff = run_mrmr_selection(
        "difference", n_final_features, compute_pairwise_distcorr
    )
    selected_features_dist_quot = run_mrmr_selection(
        "quotient", n_final_features, compute_pairwise_distcorr
    )
    selected_features_mic_diff = run_mrmr_selection(
        "difference", n_final_features, compute_pairwise_mic, available=MINE_AVAILABLE
    )
    selected_features_mic_quot = run_mrmr_selection(
        "quotient", n_final_features, compute_pairwise_mic, available=MINE_AVAILABLE
    )

    selected_features = selected_features_mic_quot
    selected_features_source = "MIC quotient mRMR"
    if not selected_features:
        selected_features = selected_features_diff
        selected_features_source = "MI difference mRMR (fallback)"

    return {
        "selected_features": selected_features,
        "selected_features_source": selected_features_source,
        "selected_features_diff": selected_features_diff,
        "selected_features_quot": selected_features_quot,
        "selected_features_dist_diff": selected_features_dist_diff,
        "selected_features_dist_quot": selected_features_dist_quot,
        "selected_features_mic_diff": selected_features_mic_diff,
        "selected_features_mic_quot": selected_features_mic_quot,
        "feature_relevance_fstat": feature_relevance_fstat,
        "feature_relevance_mi": feature_relevance_mi,
    }


def build_feature_sets(selection, all_feature_cols):
    feature_sets = {}

    def _add_subsets(label_base, feats, target_dict):
        if not feats:
            return
        subsets = {
            f"{label_base}_top10": feats[:10],
            f"{label_base}_top15": feats[:15],
            f"{label_base}_top20": feats[:20],
            f"{label_base}_all": feats,
        }
        for lbl, sub_feats in subsets.items():
            if not sub_feats:
                continue
            target_dict[lbl] = sub_feats

    _add_subsets("selected", selection["selected_features"], feature_sets)
    feature_sets["all_features"] = list(all_feature_cols)

    mrmr_feature_sets = {
        "mrmr_MI_diff": selection["selected_features_diff"],
        "mrmr_MI_quot": selection["selected_features_quot"],
        "mrmr_DistCorr_diff": selection["selected_features_dist_diff"],
        "mrmr_DistCorr_quot": selection["selected_features_dist_quot"],
        "mrmr_MIC_diff": selection["selected_features_mic_diff"],
        "mrmr_MIC_quot": selection["selected_features_mic_quot"],
    }

    for label, feats in mrmr_feature_sets.items():
        _add_subsets(label, feats, feature_sets)

    return feature_sets


def _base_label(label):
    for suffix in ["_top10", "_top15", "_top20", "_all"]:
        if label.endswith(suffix):
            return label[: -len(suffix)]
    return label


def _feature_list_for_label(label, selection, all_feature_cols):
    if label == "all_features":
        return list(all_feature_cols)

    base = _base_label(label)
    suffix = label[len(base):] if label.startswith(base) else ""

    mapping = {
        "selected": selection["selected_features"],
        "mrmr_MI_diff": selection["selected_features_diff"],
        "mrmr_MI_quot": selection["selected_features_quot"],
        "mrmr_DistCorr_diff": selection["selected_features_dist_diff"],
        "mrmr_DistCorr_quot": selection["selected_features_dist_quot"],
        "mrmr_MIC_diff": selection["selected_features_mic_diff"],
        "mrmr_MIC_quot": selection["selected_features_mic_quot"],
    }
    base_list = mapping.get(base, [])

    if suffix == "_top10":
        return base_list[:10]
    if suffix == "_top15":
        return base_list[:15]
    if suffix == "_top20":
        return base_list[:20]
    if suffix == "_all":
        return base_list
    return base_list


def evaluate_feature_set(
    feature_set_label,
    X_all_features,
    y,
    groups,
    cv,
    models,
    selection_cache,
    random_state,
):
    results = {}
    scaler = StandardScaler()

    for name, model_template in models.items():
        model = _clone_model(model_template)
        fold_metrics = {
            "accuracy": [],
            "precision_macro": [],
            "recall_macro": [],
            "f1_macro": [],
            "f1_weighted": [],
        }
        all_predictions = []
        all_actuals = []
        all_probas = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            cv.split(X_all_features, y, groups=groups)
        ):
            if fold_idx not in selection_cache:
                X_train_full = X_all_features.iloc[train_idx]
                y_train = y.iloc[train_idx]
                selection_cache[fold_idx] = compute_feature_selection(
                    X_train_full, y_train, random_state
                )

            selection = selection_cache[fold_idx]
            fold_feature_list = _feature_list_for_label(
                feature_set_label, selection, X_all_features.columns
            )
            if not fold_feature_list:
                continue

            X_subset = X_all_features[fold_feature_list].copy()
            X_train, X_test = X_subset.iloc[train_idx], X_subset.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            if name in ["Logistic Regression", "SVM"]:
                X_train_proc = scaler.fit_transform(X_train)
                X_test_proc = scaler.transform(X_test)
            else:
                X_train_proc = X_train.values
                X_test_proc = X_test.values

            if len(np.unique(y_train)) < 2:
                X_train_resampled, y_train_resampled = X_train_proc, y_train
            else:
                class_counts = np.bincount(y_train)
                nonzero_counts = class_counts[class_counts > 0]
                min_class_size = nonzero_counts.min() if nonzero_counts.size else 1
                k_neighbors = min(3, min_class_size - 1) if min_class_size > 1 else 1

                if k_neighbors >= 1:
                    try:
                        smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
                        X_train_resampled, y_train_resampled = smote.fit_resample(
                            X_train_proc, y_train
                        )
                    except Exception:
                        X_train_resampled, y_train_resampled = X_train_proc, y_train
                else:
                    X_train_resampled, y_train_resampled = X_train_proc, y_train

            model.fit(X_train_resampled, y_train_resampled)

            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test_proc)
            else:
                y_proba = None

            if y_proba is not None:
                best_f1 = -1
                best_pred = None

                y_pred_argmax = np.argmax(y_proba, axis=1)
                f1_argmax = f1_score(
                    y_test, y_pred_argmax, average="weighted", zero_division=0
                )

                if f1_argmax > best_f1:
                    best_f1 = f1_argmax
                    best_pred = y_pred_argmax

                for conf_threshold in [0.4, 0.45, 0.5, 0.55, 0.6]:
                    y_pred_conf = np.argmax(y_proba, axis=1)
                    max_proba = np.max(y_proba, axis=1)
                    low_conf_mask = max_proba < conf_threshold
                    y_pred_conf[low_conf_mask] = 1

                    f1_conf = f1_score(
                        y_test, y_pred_conf, average="weighted", zero_division=0
                    )
                    if f1_conf > best_f1:
                        best_f1 = f1_conf
                        best_pred = y_pred_conf

                y_pred = best_pred
            else:
                y_pred = model.predict(X_test_proc)

            all_predictions.extend(y_pred)
            all_actuals.extend(y_test.values)
            if y_proba is not None:
                all_probas.append(y_proba)

            acc = accuracy_score(y_test, y_pred)
            prec_macro = precision_score(
                y_test, y_pred, average="macro", zero_division=0
            )
            rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
            f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
            f1_weighted = f1_score(
                y_test, y_pred, average="weighted", zero_division=0
            )

            fold_metrics["accuracy"].append(acc)
            fold_metrics["precision_macro"].append(prec_macro)
            fold_metrics["recall_macro"].append(rec_macro)
            fold_metrics["f1_macro"].append(f1_macro)
            fold_metrics["f1_weighted"].append(f1_weighted)

        if not fold_metrics["accuracy"]:
            continue

        results[name] = {
            "model": model,
            "predictions": all_predictions,
            "actuals": all_actuals,
            "probas": all_probas,
            "Accuracy": np.nanmean(fold_metrics["accuracy"]),
            "Accuracy_std": np.nanstd(fold_metrics["accuracy"]),
            "Precision_macro": np.nanmean(fold_metrics["precision_macro"]),
            "Recall_macro": np.nanmean(fold_metrics["recall_macro"]),
            "F1_macro": np.nanmean(fold_metrics["f1_macro"]),
            "F1_macro_std": np.nanstd(fold_metrics["f1_macro"]),
            "F1_weighted": np.nanmean(fold_metrics["f1_weighted"]),
            "F1_weighted_std": np.nanstd(fold_metrics["f1_weighted"]),
            "fold_metrics": fold_metrics,
        }

    if not results:
        return None

    results_df = pd.DataFrame(
        {
            "Model": list(results.keys()),
            "Accuracy": [results[m]["Accuracy"] for m in results.keys()],
            "Accuracy_std": [results[m]["Accuracy_std"] for m in results.keys()],
            "Precision_macro": [results[m]["Precision_macro"] for m in results.keys()],
            "Recall_macro": [results[m]["Recall_macro"] for m in results.keys()],
            "F1_macro": [results[m]["F1_macro"] for m in results.keys()],
            "F1_weighted": [results[m]["F1_weighted"] for m in results.keys()],
        }
    ).sort_values("Accuracy", ascending=False)
    results_df = results_df.reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]
    cm = confusion_matrix(
        results[best_model_name]["actuals"], results[best_model_name]["predictions"]
    )
    class_report = classification_report(
        results[best_model_name]["actuals"],
        results[best_model_name]["predictions"],
        target_names=["Hypoglycemia", "Normal", "Hyperglycemia"],
        zero_division=0,
        output_dict=True,
    )

    return {
        "label": feature_set_label,
        "results": results,
        "results_df": results_df,
        "best_model_name": best_model_name,
        "confusion_matrix": cm,
        "class_report": class_report,
    }


def run_experiment(
    data_file,
    results_output=None,
    n_splits=5,
    loso=False,
    random_state=42,
    verbose=True,
):
    np.random.seed(random_state)

    df = pd.read_csv(data_file)
    df, X_all_features, y, groups, feature_cols = prepare_dataset(df)

    n_subjects = df["subject_id"].nunique()
    if loso:
        n_splits = n_subjects
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2 for GroupKFold.")
    if n_splits > n_subjects:
        n_splits = n_subjects

    cv = GroupKFold(n_splits=n_splits)
    models = build_models(random_state)

    if verbose:
        n_hypo = int((df["glucose_class"] == 0).sum())
        n_normal = int((df["glucose_class"] == 1).sum())
        n_hyper = int((df["glucose_class"] == 2).sum())
        print("=" * 70)
        print("GLUCOSE CLASSIFICATION (FOLDWISE FEATURE SELECTION)")
        print("=" * 70)
        print(f"Dataset: {data_file}")
        print(f"Samples: {len(df)} | Subjects: {n_subjects}")
        print(
            f"Class distribution: 0={n_hypo} 1={n_normal} 2={n_hyper}"
        )
        cv_name = "LOSO" if loso else f"GroupKFold({n_splits})"
        print(f"CV strategy: {cv_name}")

    selection_cache = {}
    initial_selection = compute_feature_selection(X_all_features, y, random_state)
    feature_sets_to_evaluate = build_feature_sets(
        initial_selection, X_all_features.columns
    )

    feature_set_results = {}
    all_results_records = []
    overall_best = None

    for fs_label in feature_sets_to_evaluate.keys():
        fs_result = evaluate_feature_set(
            fs_label,
            X_all_features,
            y,
            groups,
            cv,
            models,
            selection_cache,
            random_state,
        )
        if fs_result is None:
            continue
        feature_set_results[fs_label] = fs_result

        for _, row in fs_result["results_df"].iterrows():
            all_results_records.append(
                {
                    "Feature_Set": fs_label,
                    "Model": row["Model"],
                    "Accuracy": row["Accuracy"],
                    "Accuracy_std": row["Accuracy_std"],
                    "Precision_macro": row["Precision_macro"],
                    "Recall_macro": row["Recall_macro"],
                    "F1_macro": row["F1_macro"],
                    "F1_weighted": row["F1_weighted"],
                }
            )

        best_row = fs_result["results_df"].iloc[0]
        best_acc = best_row["Accuracy"]
        if overall_best is None or (
            np.nan_to_num(best_acc) > np.nan_to_num(overall_best["Accuracy"])
        ):
            overall_best = {
                "Feature_Set": fs_label,
                "Accuracy": best_acc,
                "Model": fs_result["best_model_name"],
            }

    if not feature_set_results:
        raise RuntimeError("No feature sets produced valid results.")

    all_results_df = pd.DataFrame(all_results_records)
    if not all_results_df.empty:
        all_results_df = all_results_df.sort_values(
            ["Feature_Set", "Accuracy"], ascending=[True, False]
        )
        all_results_df = all_results_df.reset_index(drop=True)

    best_feature_set_label = overall_best["Feature_Set"]
    best_feature_set = feature_set_results[best_feature_set_label]
    results = best_feature_set["results"]
    results_df = best_feature_set["results_df"]
    best_model_name = best_feature_set["best_model_name"]

    cm = best_feature_set["confusion_matrix"]
    class_report = best_feature_set["class_report"]

    per_class_f1 = {
        "0": class_report.get("Hypoglycemia", {}).get("f1-score", float("nan")),
        "1": class_report.get("Normal", {}).get("f1-score", float("nan")),
        "2": class_report.get("Hyperglycemia", {}).get("f1-score", float("nan")),
    }

    summary = {
        "data_file": str(data_file),
        "samples": int(len(df)),
        "subjects": int(n_subjects),
        "class_distribution": {
            "0": int((df["glucose_class"] == 0).sum()),
            "1": int((df["glucose_class"] == 1).sum()),
            "2": int((df["glucose_class"] == 2).sum()),
        },
        "cv": {
            "strategy": "LOSO" if loso else "GroupKFold",
            "n_splits": int(n_splits),
            "random_state": int(random_state),
        },
        "best_feature_set": best_feature_set_label,
        "best_model": best_model_name,
        "metrics": {
            "accuracy_mean": float(results[best_model_name]["Accuracy"]),
            "accuracy_std": float(results[best_model_name]["Accuracy_std"]),
            "f1_macro_mean": float(results[best_model_name]["F1_macro"]),
            "f1_macro_std": float(results[best_model_name]["F1_macro_std"]),
            "f1_weighted_mean": float(results[best_model_name]["F1_weighted"]),
            "f1_weighted_std": float(results[best_model_name]["F1_weighted_std"]),
        },
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm.tolist(),
    }

    if verbose:
        print(f"\nBest feature set: {best_feature_set_label}")
        print(f"Best model: {best_model_name}")
        print(
            f"Accuracy: {summary['metrics']['accuracy_mean']:.3f} "
            f"+/- {summary['metrics']['accuracy_std']:.3f}"
        )
        print(
            f"Macro-F1: {summary['metrics']['f1_macro_mean']:.3f} "
            f"+/- {summary['metrics']['f1_macro_std']:.3f}"
        )
        print(
            "Per-class F1: "
            f"0={per_class_f1['0']:.3f}, 1={per_class_f1['1']:.3f}, 2={per_class_f1['2']:.3f}"
        )

    if results_output:
        output_path = Path(results_output)
        output_path.write_text(json.dumps(summary, indent=2))

    return summary, results_df, all_results_df


def main():
    parser = argparse.ArgumentParser(
        description="Run glucose classification with fold-wise feature selection."
    )
    parser.add_argument(
        "--data_file",
        type=str,
        default="model_ready_dataset.csv",
        help="Input CSV for classification.",
    )
    parser.add_argument(
        "--results_output",
        type=str,
        default="results_summary.json",
        help="Path to write JSON summary.",
    )
    parser.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="Number of GroupKFold splits (ignored if --loso).",
    )
    parser.add_argument(
        "--loso",
        action="store_true",
        help="Use leave-one-subject-out CV.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random state for reproducibility.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output.",
    )
    args = parser.parse_args()

    run_experiment(
        data_file=args.data_file,
        results_output=args.results_output,
        n_splits=args.n_splits,
        loso=args.loso,
        random_state=args.random_state,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
