"""5-fold CV of the final stack's hyperparameters, one model per family.

Gives reproducible evidence for the parameters in src/train.py, using the same
StratifiedKFold (seed 42) as every experiment in the notebook. It also scores a
Ridge meta-learner on the three families' OOF predictions, which approximates
the full 7-model stack (one seed per family instead of 2-3).

Usage (from the repository root):

    python -m src.validate                     # all families
    python -m src.validate --models lgb cat    # a subset
    python -m src.validate --sample-frac 0.02  # quick smoke test
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.features import TARGET, build_preprocessor, feature_matrix, load_split
from src.train import CAT_PARAMS, LGB_PARAMS, SEED, XGB_PARAMS

warnings.filterwarnings("ignore", message="X does not have valid feature names")

MODELS = {
    "lgb": ("LightGBM", lambda: LGBMClassifier(**LGB_PARAMS, random_state=42, n_jobs=-1)),
    "cat": ("CatBoost", lambda: CatBoostClassifier(**CAT_PARAMS, random_seed=42, thread_count=-1)),
    "xgb": ("XGBoost", lambda: XGBClassifier(**XGB_PARAMS, random_state=42, n_jobs=-1)),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=Path("reports/validation_results.json"))
    args = parser.parse_args()

    train = load_split(args.data_dir / "train.csv")
    if args.sample_frac < 1.0:
        train = train.sample(frac=args.sample_frac, random_state=SEED).reset_index(drop=True)
    X, y = feature_matrix(train), train[TARGET].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    log(f"Rows: {len(X):,}  models: {args.models}")

    results = {"rows": len(X), "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)", "models": {}}
    oof = {}
    for key in args.models:
        name, make = MODELS[key]
        pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", make())])
        preds, folds, t0 = np.zeros(len(X)), [], time.time()
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            m = clone(pipe).fit(X.iloc[tr], y[tr])
            preds[va] = m.predict_proba(X.iloc[va])[:, 1]
            folds.append(roc_auc_score(y[va], preds[va]))
            log(f"{name} fold {fold}: {folds[-1]:.5f}")
        oof[key] = preds
        results["models"][name] = {
            "oof_auc": round(roc_auc_score(y, preds), 6),
            "fold_aucs": [round(f, 6) for f in folds],
            "fold_std": round(float(np.std(folds)), 6),
            "minutes": round((time.time() - t0) / 60, 1),
        }
        log(f"{name} OOF ROC-AUC: {results['models'][name]['oof_auc']:.5f}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))  # save progress after each model

    if len(oof) > 1:
        Z = np.column_stack([oof[k] for k in args.models])
        meta = cross_val_predict(RidgeClassifier(), Z, y, cv=skf, method="decision_function")
        results["ridge_stack_of_oof"] = {
            "members": [MODELS[k][0] for k in args.models],
            "oof_auc": round(roc_auc_score(y, meta), 6),
            "simple_average_auc": round(roc_auc_score(y, Z.mean(axis=1)), 6),
        }
        log(f"Ridge stack of OOF predictions: {results['ridge_stack_of_oof']['oof_auc']:.5f}")
        args.out.write_text(json.dumps(results, indent=2))

    log(f"Saved {args.out}")


if __name__ == "__main__":
    main()
