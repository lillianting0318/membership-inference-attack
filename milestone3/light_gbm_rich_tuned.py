import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
import csv
import argparse


# All rich features from v4, per model
RICH_FEATURE_KEYS = [
    "target_loss", "base_loss", "lr_score", "loss_score",
    "wbc_tiny", "wbc_default", "wbc_large",
    "diff_mean", "diff_var", "diff_std", "diff_max", "diff_min", "diff_median",
    "diff_skew", "diff_kurtosis", "diff_p10", "diff_p25", "diff_p75", "diff_p90", "diff_iqr",
    "frac_positive_diff",
    "target_token_mean", "target_token_var", "target_token_max", "target_token_min",
    "ratio_mean", "ratio_var", "ratio_min", "ratio_p10", "ratio_p25",
    "mink_20_mean", "mink_diff_20_mean", "topk_diff_20_mean",
    "text_length", "n_tokens",
]


def load_and_merge(file_360m, file_135m):
    """Load rich scores from both models and merge by ID."""
    with open(file_360m, "r") as f:
        data_360m = json.load(f)
    with open(file_135m, "r") as f:
        data_135m = json.load(f)

    scores_360m = data_360m["scores"] if "scores" in data_360m else data_360m
    scores_135m = data_135m["scores"] if "scores" in data_135m else data_135m

    map_135m = {str(s["id"]): s for s in scores_135m}

    features = []
    labels = []
    ids = []

    for s in scores_360m:
        sid = str(s["id"])
        if sid not in map_135m:
            continue

        s2 = map_135m[sid]
        row = []

        for key in RICH_FEATURE_KEYS:
            row.append(s.get(key, 0.0))
        for key in RICH_FEATURE_KEYS:
            row.append(s2.get(key, 0.0))

        row.append(s.get("wbc_default", 0) - s2.get("wbc_default", 0))
        row.append(s.get("wbc_tiny", 0) - s2.get("wbc_tiny", 0))
        row.append(s.get("wbc_large", 0) - s2.get("wbc_large", 0))
        row.append(s.get("lr_score", 0) - s2.get("lr_score", 0))
        row.append(s.get("target_loss", 0) - s2.get("target_loss", 0))
        row.append(s.get("diff_mean", 0) - s2.get("diff_mean", 0))
        row.append(s.get("diff_var", 0) - s2.get("diff_var", 0))
        row.append(s.get("frac_positive_diff", 0) - s2.get("frac_positive_diff", 0))
        row.append(abs(s.get("wbc_default", 0) - s2.get("wbc_default", 0)))
        row.append(s.get("mink_diff_20_mean", 0) - s2.get("mink_diff_20_mean", 0))

        features.append(row)
        labels.append(s.get("label", None))
        ids.append(sid)

    return np.array(features, dtype=np.float64), np.array(labels) if labels[0] is not None else None, ids


def build_feature_names():
    names = []
    for prefix in ["360m", "135m"]:
        for key in RICH_FEATURE_KEYS:
            names.append(f"{key}_{prefix}")
    names += [
        "wbc_default_diff", "wbc_tiny_diff", "wbc_large_diff",
        "lr_diff", "target_loss_diff", "diff_mean_diff", "diff_var_diff",
        "frac_positive_diff_diff", "abs_wbc_default_diff", "mink_diff_20_mean_diff",
    ]
    return names


def evaluate(y_true, y_score, name=""):
    auc = roc_auc_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    tpr_at_01 = tpr[np.argmin(np.abs(fpr - 0.01))]
    tpr_at_05 = tpr[np.argmin(np.abs(fpr - 0.05))]
    tpr_at_10 = tpr[np.argmin(np.abs(fpr - 0.10))]

    print(f"  {name} AUC: {auc:.4f}")
    print(f"  {name} TPR@1%FPR: {tpr_at_01:.4f}")
    print(f"  {name} TPR@5%FPR: {tpr_at_05:.4f}")
    print(f"  {name} TPR@10%FPR: {tpr_at_10:.4f}")
    return auc


def tune_lightgbm(X_train, y_train, n_trials=100):
    """Tune LightGBM hyperparameters using Optuna."""
    import optuna
    import lightgbm as lgb

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 64),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "verbose": -1,
        }

        clf = lgb.LGBMClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc")
        return scores.mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest trial:")
    print(f"  AUC: {study.best_trial.value:.4f}")
    print(f"  Params: {study.best_trial.params}")

    return study.best_trial.params


def main():
    parser = argparse.ArgumentParser(description="Rich Feature Ensemble Classifier with Hyperparameter Tuning")
    parser.add_argument("--train_360m", type=str, required=True)
    parser.add_argument("--train_135m", type=str, required=True)
    parser.add_argument("--dev_360m", type=str, default=None)
    parser.add_argument("--dev_135m", type=str, default=None)
    parser.add_argument("--test_360m", type=str, default=None)
    parser.add_argument("--test_135m", type=str, default=None)
    parser.add_argument("--output_csv", type=str, default="submission_rich_ensemble.csv")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning")
    parser.add_argument("--n_trials", type=int, default=100, help="Number of Optuna trials")
    args = parser.parse_args()

    feature_names = build_feature_names()

    # Load train
    print("Loading train data...")
    X_train, y_train, train_ids = load_and_merge(args.train_360m, args.train_135m)
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=1e6, neginf=-1e6)
    print(f"Train: {len(X_train)} samples, {int(sum(y_train))} members, {int(len(y_train) - sum(y_train))} non-members")
    print(f"Features: {X_train.shape[1]} ({len(feature_names)} named)")

    # =============================================
    # Logistic Regression
    # =============================================
    print("\n" + "=" * 50)
    print("LOGISTIC REGRESSION")
    print("=" * 50)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    lr_clf = LogisticRegression(random_state=42, max_iter=1000)
    lr_cv = cross_val_score(lr_clf, X_train_scaled, y_train, cv=5, scoring="roc_auc")
    print(f"Cross-validated AUC: {lr_cv.mean():.4f} (+/- {lr_cv.std():.4f})")

    lr_clf.fit(X_train_scaled, y_train)
    lr_train_probs = lr_clf.predict_proba(X_train_scaled)[:, 1]
    evaluate(y_train, lr_train_probs, "Train")

    # =============================================
    # LightGBM (with optional tuning)
    # =============================================
    print("\n" + "=" * 50)
    print("LIGHTGBM")
    print("=" * 50)

    lgb_clf = None
    try:
        import lightgbm as lgb

        if args.tune:
            print(f"\nRunning Optuna hyperparameter tuning ({args.n_trials} trials)...")
            best_params = tune_lightgbm(X_train, y_train, n_trials=args.n_trials)
            best_params["random_state"] = 42
            best_params["verbose"] = -1
            lgb_clf = lgb.LGBMClassifier(**best_params)
        else:
            lgb_clf = lgb.LGBMClassifier(
                n_estimators=500,
                max_depth=5,
                learning_rate=0.03,
                num_leaves=20,
                min_child_samples=30,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=0.5,
                reg_lambda=0.5,
                random_state=42,
                verbose=-1,
            )

        lgb_cv = cross_val_score(lgb_clf, X_train, y_train, cv=5, scoring="roc_auc")
        print(f"Cross-validated AUC: {lgb_cv.mean():.4f} (+/- {lgb_cv.std():.4f})")

        lgb_clf.fit(X_train, y_train)
        lgb_train_probs = lgb_clf.predict_proba(X_train)[:, 1]
        evaluate(y_train, lgb_train_probs, "Train")

        # Top 20 feature importance
        print(f"\nTop 20 feature importance:")
        importances = lgb_clf.feature_importances_
        sorted_idx = np.argsort(importances)[::-1]
        for rank, idx in enumerate(sorted_idx[:20]):
            name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
            print(f"  {rank+1:>2}. {name:<30} {importances[idx]:>6}")

    except ImportError:
        print("LightGBM not installed. pip install lightgbm")

    # =============================================
    # Stacked ensemble
    # =============================================
    if lgb_clf:
        print("\n" + "=" * 50)
        print("STACKED ENSEMBLE")
        print("=" * 50)

        stacked_train = 0.5 * lr_train_probs + 0.5 * lgb_train_probs
        evaluate(y_train, stacked_train, "Train")

    # =============================================
    # Validate on dev
    # =============================================
    best_w = 0.3
    if args.dev_360m and args.dev_135m:
        print("\n" + "=" * 50)
        print("VALIDATION RESULTS")
        print("=" * 50)

        X_dev, y_dev, dev_ids = load_and_merge(args.dev_360m, args.dev_135m)
        X_dev = np.nan_to_num(X_dev, nan=0.0, posinf=1e6, neginf=-1e6)
        X_dev_scaled = scaler.transform(X_dev)

        wbc_idx = RICH_FEATURE_KEYS.index("wbc_default")
        print("\nWBC 360M default alone:")
        evaluate(y_dev, X_dev[:, wbc_idx], "Dev")

        lr_dev_probs = lr_clf.predict_proba(X_dev_scaled)[:, 1]
        print("\nLogistic Regression:")
        evaluate(y_dev, lr_dev_probs, "Dev")

        if lgb_clf:
            lgb_dev_probs = lgb_clf.predict_proba(X_dev)[:, 1]
            print("\nLightGBM:")
            evaluate(y_dev, lgb_dev_probs, "Dev")

            print("\nWeight search:")
            best_w = 0.5
            best_auc = 0
            for w in np.arange(0.0, 1.05, 0.1):
                combo = w * lr_dev_probs + (1 - w) * lgb_dev_probs
                auc = roc_auc_score(y_dev, combo)
                marker = ""
                if auc > best_auc:
                    best_auc = auc
                    best_w = w
                    marker = " <-- best"
                print(f"  w={w:.1f}: AUC={auc:.4f}{marker}")

            print(f"\nBest weight: LR={best_w:.1f}, LightGBM={1-best_w:.1f}")
            print(f"Best stacked dev AUC: {best_auc:.4f}")

    # =============================================
    # Predict on test
    # =============================================
    if args.test_360m and args.test_135m:
        print("\n" + "=" * 50)
        print("GENERATING TEST PREDICTIONS")
        print("=" * 50)

        X_test, _, test_ids = load_and_merge(args.test_360m, args.test_135m)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=1e6, neginf=-1e6)
        X_test_scaled = scaler.transform(X_test)

        lr_test_probs = lr_clf.predict_proba(X_test_scaled)[:, 1]

        if lgb_clf:
            lgb_test_probs = lgb_clf.predict_proba(X_test)[:, 1]
            test_probs = best_w * lr_test_probs + (1 - best_w) * lgb_test_probs
            print(f"Using best weight: LR={best_w:.1f}, LightGBM={1-best_w:.1f}")
        else:
            test_probs = lr_test_probs

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "is_member"])
            for i, sid in enumerate(test_ids):
                writer.writerow([sid, test_probs[i]])

        print(f"Submission saved to {args.output_csv} ({len(test_probs)} samples)")


if __name__ == "__main__":
    main()
