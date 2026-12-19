"""Train the final 7-model stacking ensemble and write a Kaggle submission.

This reproduces the final submission from the notebook (public LB 0.95372)
as a standalone script.

Usage (from the repository root):

    python -m src.train                       # full run, writes submissions/
    python -m src.train --holdout 0.2         # also report hold-out ROC-AUC
    python -m src.train --sample-frac 0.05    # quick smoke test on 5% of rows
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import ID_COL, TARGET, build_preprocessor, feature_matrix, load_split

SEED = 42

# Benign sklearn/LightGBM interop noise inside StackingClassifier.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

CAT_PARAMS = {
    "iterations": 880,
    "learning_rate": 0.11245020016843169,
    "depth": 4,
    "l2_leaf_reg": 10,
    "random_strength": 0.6727445963744507,
    "border_count": 92,
    "verbose": 0,
}

LGB_PARAMS = {
    "n_estimators": 838,
    "learning_rate": 0.1076,
    "num_leaves": 153,
    "max_depth": 3,
    "min_child_samples": 87,
    "subsample": 0.93,
    "colsample_bytree": 0.536,
    "verbose": -1,
}

XGB_PARAMS = {
    "learning_rate": 0.027,
    "n_estimators": 9750,
    "max_depth": 3,
    "reg_alpha": 10.27,
    "reg_lambda": 17.632,
    "min_child_weight": 12,
    "subsample": 0.959,
    "colsample_bytree": 0.453,
    "colsample_bylevel": 0.884,
    "max_delta_step": 7.597,
    "gamma": 0.014,
}


def build_model(n_folds: int = 5) -> Pipeline:
    """Preprocessor + 7 seed-varied GBMs stacked under a RidgeClassifier."""
    base_models = [
        ("cat_1", CatBoostClassifier(**CAT_PARAMS, random_seed=777)),
        ("cat_2", CatBoostClassifier(**CAT_PARAMS, random_seed=42)),
        ("lgb_1", LGBMClassifier(**LGB_PARAMS, random_state=42)),
        ("lgb_2", LGBMClassifier(**LGB_PARAMS, random_state=1234)),
        ("xgb_1", XGBClassifier(**XGB_PARAMS, random_state=99)),
        ("xgb_2", XGBClassifier(**XGB_PARAMS, random_state=42)),
        ("xgb_3", XGBClassifier(**XGB_PARAMS, random_state=2024)),
    ]
    stacker = StackingClassifier(
        estimators=base_models,
        final_estimator=RidgeClassifier(),
        cv=StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED),
        stack_method="predict_proba",
        n_jobs=-1,
    )
    return Pipeline([("preprocessor", build_preprocessor()), ("stack", stacker)])


def predict_proba(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """RidgeClassifier has no predict_proba: squash its decision scores with a
    sigmoid. The ranking (and so ROC-AUC) is unchanged; this just keeps the
    submission in [0, 1]."""
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("submissions/fusion_ridge_stack.csv"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--holdout", type=float, default=0.0,
                        help="Fraction of train held out to report ROC-AUC before the final fit.")
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="Subsample train/test rows (for quick smoke tests).")
    args = parser.parse_args()

    train = load_split(args.data_dir / "train.csv")
    test = load_split(args.data_dir / "test.csv")
    if args.sample_frac < 1.0:
        train = train.sample(frac=args.sample_frac, random_state=SEED)
        test = test.sample(frac=args.sample_frac, random_state=SEED)

    X, y = feature_matrix(train), train[TARGET]
    print(f"Train: {X.shape}, Test: {test.shape}, positive rate: {y.mean():.3f}")

    if args.holdout > 0:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=args.holdout, stratify=y, random_state=SEED
        )
        t0 = time.time()
        model = build_model(args.n_folds).fit(X_tr, y_tr)
        auc = roc_auc_score(y_val, predict_proba(model, X_val))
        print(f"Hold-out ROC-AUC ({args.holdout:.0%} of train): {auc:.5f}  [{time.time() - t0:.0f}s]")

    t0 = time.time()
    model = build_model(args.n_folds).fit(X, y)
    print(f"Fitted final stack on all training rows [{time.time() - t0:.0f}s]")

    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: predict_proba(model, feature_matrix(test))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.out, index=False)
    print(f"Wrote {len(submission):,} predictions to {args.out}")


if __name__ == "__main__":
    main()
