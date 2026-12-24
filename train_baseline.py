"""Train a LightGBM classifier for cell role prediction.

Splits by sheet (not by cell) to prevent data leakage.
Supports both coarse (9-class) and fine-grained (13-class) modes.

Usage:
    python train_baseline.py                     # coarse 9-class (default)
    python train_baseline.py --fine-grained      # fine-grained 13-class
    python train_baseline.py --wandb             # log to W&B
"""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import LabelEncoder

import config
from label_utils import (
    CELL_LABELS,
    COARSE_LABELS,
    normalize_label,
    clamp_header_level,
)


FEATURE_COLS = [
    "row", "col", "rel_row", "rel_col", "dist_from_origin",
    "is_empty", "is_numeric", "is_date",
    "string_length", "digit_ratio", "letter_ratio", "upper_ratio",
    "has_special_chars", "word_count",
    "is_bold", "is_italic", "is_underline", "is_merged",
    "has_border_top", "has_border_left", "has_border_bottom", "has_border_right",
    "indent",
    "has_formula", "formula_type_idx", "formula_ref_count", "formula_cross_sheet",
    "neighbor_above_empty", "neighbor_above_numeric", "neighbor_above_type",
    "neighbor_below_empty", "neighbor_below_numeric", "neighbor_below_type",
    "neighbor_left_empty", "neighbor_left_numeric", "neighbor_left_type",
    "neighbor_right_empty", "neighbor_right_numeric", "neighbor_right_type",
    "empty_neighbor_count", "numeric_neighbor_count",
    "at_top_edge", "at_left_edge", "at_bottom_edge", "at_right_edge",
    # textual / punctuation features
    "starts_footnote", "has_footnote_ref", "ends_colon", "has_parenthetical",
    "is_all_caps", "has_numbering", "has_unit",
    "char_diversity", "special_char_ratio", "line_count",
    "token_len_var", "leading_spaces",
    "starts_paren", "ends_paren", "has_internal_colon",
]


def load_data(fine_grained: bool = False) -> pd.DataFrame:
    parquet_path = config.DATA_DIR / "features.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"{parquet_path} not found. Run features.py first."
        )
    df = pd.read_parquet(parquet_path)

    if fine_grained:
        df["label"] = df["label"].apply(clamp_header_level)
        target_labels = CELL_LABELS
    else:
        df["label"] = df["label"].apply(normalize_label)
        target_labels = COARSE_LABELS

    df = df[df["label"].isin(target_labels)].copy()
    return df


def train(fine_grained: bool = False, use_wandb: bool = False):
    try:
        import wandb
        _has_wandb = True
    except ImportError:
        _has_wandb = False

    target_labels = CELL_LABELS if fine_grained else COARSE_LABELS
    mode_str = "fine-grained (13-class)" if fine_grained else "coarse (9-class)"

    df = load_data(fine_grained)
    print(f"Mode: {mode_str}")
    print(f"Total samples: {len(df)}")
    print(f"Sheets: {df['sheet_id'].nunique()}")
    print(f"Label distribution:\n{df['label'].value_counts()}\n")

    le = LabelEncoder()
    df["label_enc"] = le.fit_transform(df["label"])

    X = df[FEATURE_COLS].values
    y = df["label_enc"].values
    groups = df["sheet_id"].values

    n_splits = min(5, df["sheet_id"].nunique())
    gkf = GroupKFold(n_splits=n_splits)

    all_preds = np.zeros(len(df), dtype=int)
    fold_metrics = []

    if use_wandb and _has_wandb:
        wandb.init(
            project="spreadsheet-graph",
            group="lightgbm",
            name=f"lgbm_{mode_str.split()[0]}",
            config={"mode": mode_str, "n_splits": n_splits},
        )

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        train_data = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS)
        val_data = lgb.Dataset(X_val, label=y_val, feature_name=FEATURE_COLS,
                               reference=train_data)

        params = {
            "objective": "multiclass",
            "num_class": len(target_labels),
            "metric": "multi_logloss",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 10,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "is_unbalance": True,
            "verbose": -1,
        }

        model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
        )

        proba = model.predict(X_val)
        preds = proba.argmax(axis=1)
        all_preds[val_idx] = preds

        acc = (preds == y_val).mean()
        fold_metrics.append(acc)
        print(f"Fold {fold_idx}: accuracy = {acc:.4f}")

    print(f"\nMean CV accuracy: {np.mean(fold_metrics):.4f} (+/- {np.std(fold_metrics):.4f})")
    print("\nClassification Report (all folds pooled):")
    print(classification_report(y, all_preds, target_names=le.classes_))
    print("Confusion Matrix:")
    print(confusion_matrix(y, all_preds))

    if use_wandb and _has_wandb:
        wandb.log({
            "mean_cv_accuracy": float(np.mean(fold_metrics)),
            "std_cv_accuracy": float(np.std(fold_metrics)),
        })
        wandb.finish()

    # Train final model on all data
    print("\nTraining final model on all data...")
    full_train = lgb.Dataset(X, label=y, feature_name=FEATURE_COLS)
    final_model = lgb.train(
        {**params, "verbose": -1},
        full_train,
        num_boost_round=500,
    )

    suffix = "_finegrained" if fine_grained else ""
    model_path = config.DATA_DIR / f"lightgbm_model{suffix}.txt"
    final_model.save_model(str(model_path))
    print(f"Model saved to {model_path}")

    label_map = {int(i): name for i, name in enumerate(le.classes_)}
    with open(config.DATA_DIR / f"label_map{suffix}.json", "w") as f:
        json.dump(label_map, f, indent=2)

    importance = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance": final_model.feature_importance(importance_type="gain"),
    }).sort_values("importance", ascending=False)
    print("\nTop features by gain:")
    print(importance.head(15).to_string(index=False))

    return final_model, le


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train LightGBM baseline")
    parser.add_argument("--fine-grained", action="store_true",
                        help="Use 13 fine-grained classes instead of 9 coarse")
    parser.add_argument("--wandb", action="store_true", help="Log to W&B")
    args = parser.parse_args()
    train(fine_grained=args.fine_grained, use_wandb=args.wandb)
