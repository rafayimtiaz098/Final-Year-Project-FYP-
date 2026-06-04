import argparse
import json
import os
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import joblib
import numpy as np
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, learning_curve
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.preprocessing import full_preprocessing_pipeline, load_preprocessed

warnings.filterwarnings("ignore")


CONFIG = {
    "data_dir": "data/raw",
    "processed_dir": "data/processed",
    "models_dir": "models/saved",
    "results_dir": "models/results",
    "random_state": 42,
    "cv_folds": 5,
    "n_jobs": 1,
    "train_sample_size_fast": 12000,
    "train_sample_size_full": 30000,
    "cv_sample_size": 15000,
    "lc_sample_size": 12000,
    "per_model_limits": {
        "Random Forest": 20000,
        "SVM": 6000,
        "Decision Tree": 30000,
        "Logistic Regression": 25000,
        "Neural Network": 12000,
    },
}

for directory in [CONFIG["models_dir"], CONFIG["results_dir"]]:
    os.makedirs(directory, exist_ok=True)


def get_models_and_grids(fast_mode=False):
    """Return models and optional hyperparameter grids."""
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            n_jobs=1,
            random_state=CONFIG["random_state"],
            class_weight="balanced",
        ),
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=False,
            class_weight="balanced",
            random_state=CONFIG["random_state"],
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15,
            random_state=CONFIG["random_state"],
            class_weight="balanced",
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=CONFIG["random_state"],
            class_weight="balanced",
        ),
        "Neural Network": MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            max_iter=80,
            early_stopping=True,
            random_state=CONFIG["random_state"],
        ),
    }

    if fast_mode:
        return models, {name: None for name in models}

    grids = {
        "Random Forest": {
            "n_estimators": [100, 200],
            "max_depth": [15, 20, None],
            "min_samples_split": [2, 5],
        },
        "SVM": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
        },
        "Decision Tree": {
            "max_depth": [10, 15, 20],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
        "Logistic Regression": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["lbfgs", "saga"],
        },
        "Neural Network": {
            "hidden_layer_sizes": [(128, 64), (256, 128, 64)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001],
            "max_iter": [80, 120],
        },
    }
    return models, grids


def stratified_sample(X, y, max_rows, min_per_class=50):
    """Sample rows while keeping every class represented."""
    if len(X) <= max_rows:
        return X, y

    rng = np.random.default_rng(CONFIG["random_state"])
    classes, counts = np.unique(y, return_counts=True)

    min_required = min_per_class * len(classes)
    if max_rows < min_required:
        min_per_class = max(1, max_rows // len(classes))

    selected = []
    base_take = {}
    per_class_indices = {
        cls: rng.permutation(np.flatnonzero(y == cls)) for cls in classes
    }

    for cls, count in zip(classes, counts):
        take = min(int(count), min_per_class)
        base_take[cls] = take
        selected.extend(per_class_indices[cls][:take].tolist())

    remaining_budget = max_rows - len(selected)
    if remaining_budget > 0:
        extras = []
        for cls, count in zip(classes, counts):
            leftover = int(count) - base_take[cls]
            if leftover > 0:
                extras.extend(per_class_indices[cls][base_take[cls]:].tolist())

        if extras:
            extras = rng.permutation(np.array(extras, dtype=int))
            selected.extend(extras[:remaining_budget].tolist())

    selected = np.array(selected, dtype=int)
    rng.shuffle(selected)
    return X[selected], y[selected]


def get_safe_cv_folds(y, requested_folds):
    """Return a valid number of folds for the current labels."""
    _, counts = np.unique(y, return_counts=True)
    return max(2, min(int(requested_folds), int(counts.min())))


def apply_smote(X_train, y_train):
    """Balance classes with safe oversampling."""
    print("\n[+] Applying balancing ...")

    unique, counts = np.unique(y_train, return_counts=True)
    print("    Before balancing:")
    for cls, count in zip(unique, counts):
        print(f"      class {cls}: {count:,}")

    min_samples = int(counts.min())
    majority = int(counts.max())
    target = min(majority, max(3000, min_samples * 3))
    sampling_strategy = {
        int(cls): target for cls, count in zip(unique, counts) if int(count) < target
    }

    if not sampling_strategy:
        print("    Classes are already balanced enough; skipping oversampling.")
        return X_train, y_train

    if min_samples < 2:
        sampler = RandomOverSampler(
            sampling_strategy=sampling_strategy,
            random_state=CONFIG["random_state"],
        )
    else:
        sampler = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=min(5, min_samples - 1),
            random_state=CONFIG["random_state"],
        )

    X_res, y_res = sampler.fit_resample(X_train, y_train)

    unique_res, counts_res = np.unique(y_res, return_counts=True)
    print("    After balancing:")
    for cls, count in zip(unique_res, counts_res):
        print(f"      class {cls}: {count:,}")
    print(f"    Total rows: {len(X_res):,}")
    return X_res, y_res


def prepare_training_data(X_train, y_train, fast_mode=False):
    """Create a smaller balanced training set for faster training."""
    max_rows = (
        CONFIG["train_sample_size_fast"] if fast_mode else CONFIG["train_sample_size_full"]
    )
    X_sample, y_sample = stratified_sample(
        X_train,
        y_train,
        max_rows=max_rows,
        min_per_class=100,
    )

    print("\n[+] Training subset:")
    print(f"    Original rows: {len(X_train):,}")
    print(f"    Sampled rows : {len(X_sample):,}")
    return apply_smote(X_sample, y_sample)


def get_model_training_data(X_train, y_train, model_name):
    """Apply model-specific row limits for faster fitting."""
    limit = CONFIG["per_model_limits"].get(model_name, len(X_train))
    X_model, y_model = stratified_sample(
        X_train,
        y_train,
        max_rows=limit,
        min_per_class=80,
    )
    print(f"  Training rows used: {len(X_model):,}")
    return X_model, y_model


def tune_hyperparameters(model, param_grid, X_train, y_train, model_name):
    """Tune hyperparameters when enabled, otherwise fit defaults."""
    if param_grid is None:
        print(f"  [fast] Skipping tuning for {model_name}")
        model.fit(X_train, y_train)
        return model, {}

    folds = get_safe_cv_folds(y_train, 3)
    print(f"\n[+] GridSearchCV: {model_name} ({folds} folds)")

    try:
        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=CONFIG["random_state"],
        )
        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring="f1_weighted",
            n_jobs=CONFIG["n_jobs"],
            verbose=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        print(f"  Best params : {search.best_params_}")
        print(f"  Best CV F1  : {search.best_score_:.4f}")
        return search.best_estimator_, search.best_params_
    except Exception as exc:
        print(f"  Grid search failed for {model_name}: {exc}")
        print("  Falling back to default model parameters.")
        model.fit(X_train, y_train)
        return model, {}


def cross_validate_model(model, X, y, model_name):
    """Run safe cross-validation on a sampled dataset."""
    folds = get_safe_cv_folds(y, CONFIG["cv_folds"])
    print(f"\n[+] Cross-validation: {model_name} ({folds} folds)")

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=CONFIG["random_state"],
    )
    results = {}
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_weighted", "F1-Score"),
        ("precision_weighted", "Precision"),
        ("recall_weighted", "Recall"),
    ]

    for scoring, label in metrics:
        scores = cross_val_score(
            clone(model),
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=CONFIG["n_jobs"],
        )
        results[scoring] = {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "scores": scores.tolist(),
        }
        print(f"    {label:<12}: {scores.mean():.4f} +/- {scores.std():.4f}")

    return results


def compute_roc_auc(model, X_test, y_test, label_names):
    """Compute per-class ROC/AUC safely for multiclass models."""
    print("\n[+] ROC / AUC ...")
    n_classes = len(label_names)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
        if y_score.ndim == 1:
            y_score = np.column_stack([-y_score, y_score])
    else:
        print("    Skipping ROC/AUC: model does not provide confidence scores.")
        return {"macro_avg_auc": None}

    model_classes = getattr(model, "classes_", np.arange(y_score.shape[1]))
    class_to_column = {int(cls): idx for idx, cls in enumerate(model_classes)}

    roc = {}
    auc_values = []
    for class_index, class_name in enumerate(label_names):
        if class_index >= y_bin.shape[1] or class_index not in class_to_column:
            continue

        y_true = y_bin[:, class_index]
        if len(np.unique(y_true)) < 2:
            continue

        column = class_to_column[class_index]
        fpr, tpr, _ = roc_curve(y_true, y_score[:, column])
        roc_auc = auc(fpr, tpr)
        roc[class_name] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(roc_auc),
        }
        auc_values.append(float(roc_auc))
        print(f"    AUC [{class_name:<18}]: {roc_auc:.4f}")

    roc["macro_avg_auc"] = float(np.mean(auc_values)) if auc_values else None
    print(f"    Macro AUC: {roc['macro_avg_auc']}")
    return roc


def compute_learning_curves(model, X_train, y_train, model_name):
    """Compute learning curves on a safe training subset."""
    folds = get_safe_cv_folds(y_train, 3)
    print(f"\n[+] Learning curves: {model_name} ({folds} folds)")

    train_sizes, train_scores, val_scores = learning_curve(
        clone(model),
        X_train,
        y_train,
        cv=StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=CONFIG["random_state"],
        ),
        train_sizes=np.linspace(0.1, 1.0, 5),
        scoring="f1_weighted",
        n_jobs=CONFIG["n_jobs"],
    )

    train_mean = train_scores.mean(axis=1)
    val_mean = val_scores.mean(axis=1)
    gap = float(train_mean[-1] - val_mean[-1])
    print(
        f"    Train F1: {train_mean[-1]:.4f}  "
        f"Val F1: {val_mean[-1]:.4f}  "
        f"{'Overfit' if gap > 0.05 else 'Good fit'}"
    )
    return {
        "train_sizes": train_sizes.tolist(),
        "train_mean": train_mean.tolist(),
        "train_std": train_scores.std(axis=1).tolist(),
        "val_mean": val_mean.tolist(),
        "val_std": val_scores.std(axis=1).tolist(),
    }


def evaluate_model(model, X_test, y_test, label_names, model_name):
    """Compute standard evaluation metrics."""
    print(f"\n[+] Evaluating: {model_name}")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    labels = list(range(len(label_names)))

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=label_names,
        zero_division=0,
    )

    print(f"  Accuracy : {accuracy * 100:.2f}%")
    print(f"  Precision: {precision * 100:.2f}%")
    print(f"  Recall   : {recall * 100:.2f}%")
    print(f"  F1-Score : {f1 * 100:.2f}%")

    return {
        "model_name": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "y_pred": y_pred.tolist(),
    }


def save_model(model, name):
    """Save a trained model to disk."""
    path = os.path.join(CONFIG["models_dir"], name.replace(" ", "_").lower() + ".pkl")
    joblib.dump(model, path)
    print(f"  Saved: {path}")


def save_results(all_results):
    """Persist result JSON without raw predictions."""
    cleaned = {
        name: {key: value for key, value in result.items() if key != "y_pred"}
        for name, result in all_results.items()
    }
    path = os.path.join(CONFIG["results_dir"], "all_results.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(cleaned, handle, indent=2)
    print(f"\n[+] Results saved -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="Skip grid search.")
    parser.add_argument("--no-cv", action="store_true", help="Skip cross-validation.")
    parser.add_argument("--no-lc", action="store_true", help="Skip learning curves.")
    args = parser.parse_args()

    np.random.seed(CONFIG["random_state"])

    print("\n" + "=" * 70)
    print("  ML-BASED CYBER ATTACK DETECTION - FYP TRAINING PIPELINE")
    print("  Muhammad Rafay Imtiaz | 2022-ag-6278 | UAF Sub Campus TTS")
    print("=" * 70)

    cached = all(
        os.path.exists(os.path.join(CONFIG["processed_dir"], filename))
        for filename in ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"]
    )

    if cached:
        print("\n[+] Loading cached preprocessed data ...")
        X_tr, X_te, y_tr, y_te, _scaler, le, _features = load_preprocessed(
            CONFIG["processed_dir"]
        )
    else:
        print("\n[+] Running preprocessing pipeline ...")
        X_tr, X_te, y_tr, y_te, _scaler, le, _features = full_preprocessing_pipeline(
            CONFIG["data_dir"]
        )

    label_names = list(le.classes_)
    print(f"\n  Train : {X_tr.shape[0]:,} x {X_tr.shape[1]}")
    print(f"  Test  : {X_te.shape[0]:,} x {X_te.shape[1]}")
    print(f"  Labels: {label_names}")

    X_bal, y_bal = prepare_training_data(X_tr, y_tr, fast_mode=args.fast)
    models, grids = get_models_and_grids(fast_mode=args.fast)

    cv_X = cv_y = None
    if not args.no_cv:
        cv_X, cv_y = stratified_sample(
            X_tr,
            y_tr,
            max_rows=CONFIG["cv_sample_size"],
            min_per_class=100,
        )

    all_results = {}
    failures = {}

    for name, model in models.items():
        print(f"\n{'-' * 70}\n  MODEL: {name}\n{'-' * 70}")
        try:
            X_model, y_model = get_model_training_data(X_bal, y_bal, name)

            started = time.time()
            best_model, best_params = tune_hyperparameters(
                model,
                grids[name],
                X_model,
                y_model,
                name,
            )
            train_time = time.time() - started

            result = evaluate_model(best_model, X_te, y_te, label_names, name)
            result["training_time"] = train_time
            result["best_params"] = best_params

            if cv_X is not None and cv_y is not None:
                result["cross_validation"] = cross_validate_model(best_model, cv_X, cv_y, name)

            result["roc_auc"] = compute_roc_auc(best_model, X_te, y_te, label_names)

            if not args.no_lc:
                lc_X, lc_y = stratified_sample(
                    X_model,
                    y_model,
                    max_rows=CONFIG["lc_sample_size"],
                    min_per_class=80,
                )
                result["learning_curves"] = compute_learning_curves(
                    best_model,
                    lc_X,
                    lc_y,
                    name,
                )

            all_results[name] = result
            save_model(best_model, name)
        except Exception as exc:
            failures[name] = str(exc)
            print(f"  ERROR while training {name}: {exc}")

    if not all_results:
        raise RuntimeError(f"No model finished successfully. Failures: {failures}")

    if failures:
        all_results["failures"] = failures

    save_results(all_results)

    print("\n" + "=" * 70)
    print(f"  {'Model':<25} {'Accuracy':>10} {'F1':>8} {'AUC':>10}")
    print("  " + "-" * 58)
    for name, result in all_results.items():
        if name == "failures":
            continue
        auc_value = result.get("roc_auc", {}).get("macro_avg_auc")
        auc_text = f"{auc_value:>8.4f}" if isinstance(auc_value, (int, float)) else "   n/a  "
        print(
            f"  {name:<25} {result['accuracy'] * 100:>9.2f}% "
            f"{result['f1'] * 100:>7.2f}% {auc_text}"
        )
    print("=" * 70)

    best = max(
        (name for name in all_results if name != "failures"),
        key=lambda model_name: all_results[model_name]["f1"],
    )
    print(f"\nBest model: {best} (F1={all_results[best]['f1'] * 100:.2f}%)")
    if failures:
        print(f"Models with errors: {failures}")
    print("\nDone!  ->  streamlit run app.py\n")


if __name__ == "__main__":
    main()
