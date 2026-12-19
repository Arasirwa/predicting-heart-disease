# 🫀 Predicting Heart Disease: Kaggle Playground Series S6E2

Predicting the probability of heart disease from 13 clinical measurements, using clinical feature engineering and a stacked gradient-boosting ensemble.

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![Metric](https://img.shields.io/badge/metric-ROC--AUC-informational)
![Public LB](https://img.shields.io/badge/public%20LB-0.95372-success)

| | |
|---|---|
| **Competition** | [Kaggle Playground Series S6E2](https://www.kaggle.com/competitions/playground-series-s6e2) |
| **Task** | Binary classification (probability output) |
| **Data** | 630k training rows, synthetically generated from the UCI heart-disease dataset |
| **Metric** | ROC-AUC |
| **Final result** | **0.95372 public leaderboard** with a 7-model Ridge-stacked GBM ensemble |

---

## Results

All models were evaluated with the same 5-fold `StratifiedKFold` (seed 42), so the scores are directly comparable.

| Model | 5-fold OOF ROC-AUC |
|---|---|
| Logistic Regression + clinical features (baseline) | 0.95295 |
| LightGBM (default) | 0.9552 |
| LightGBM (Optuna, 30 trials) | 0.95536 |
| CatBoost (default) | 0.95541 |
| CatBoost (tuned) | 0.95548 |
| LightGBM + CatBoost weighted blend (28 / 72) | 0.95550 |
| *Final stack's hyperparameters, one seed per family:* | |
| LightGBM | 0.95546 |
| CatBoost | 0.95549 |
| XGBoost | 0.95547 |
| Ridge stack of the three OOF predictions | **0.95554** |
| **Submitted: 7-model stack (2× CatBoost, 2× LightGBM, 3× XGBoost) → Ridge** | **Public LB 0.95372** |

The stack's hyperparameters were re-validated with [`src/validate.py`](src/validate.py) on the same folds (results in [`reports/validation_results.json`](reports/validation_results.json)). Every family matches or beats the Optuna-tuned models, and stacking them gives the best CV score in the project.

The strong baseline told me early that most of the signal is in the clinical variables. The remaining gains came from model flexibility and ensemble diversity. Those gains get small fast above ~0.955, which reflects the label noise in the synthetic data.

---

## Approach

### 1. Exploratory data analysis: "digit preference"
BP and cholesterol show large, unnatural spikes at exact multiples of 10 (BP at 120/130/140, cholesterol at 200/240). This is **digit preference**: clinicians round readings, and the synthetic generator learned and amplified that habit. Extreme values (BP > 180, cholesterol > 400) were **kept**, because they are rare but biologically valid high-risk signals, not errors.

<p align="center">
  <img src="reports/figures/bp_distribution.png" width="48%" />
  <img src="reports/figures/cholesterol_distribution.png" width="48%" />
</p>

### 2. Clinical feature engineering
* **`hr_efficiency` = `max_hr / (220 − age)`**: the achieved heart rate relative to the age-predicted maximum. A low value during exercise testing (chronotropic incompetence) is a known cardiac risk marker. It ranks **4th in LightGBM feature importance**, ahead of most raw inputs.
* **`bp_category`**: systolic BP mapped to ACC/AHA stages (normal / elevated / stage 1 / stage 2). This smooths over the rounding spikes and gives linear models a meaningful step function.

<p align="center"><img src="reports/figures/feature_importance_lgbm.png" width="60%" /></p>

### 3. Validation and baseline
* All preprocessing (scaling, one-hot encoding) lives inside an sklearn `Pipeline`, so it is fit **within each fold** and doesn't leak.
* The logistic regression baseline reached **0.9530 ± 0.0004**. Its learning curve is flat from ~100k rows with no train/validation gap: high bias, not overfitting. More data wouldn't help, so a more flexible model was the next step.

<p align="center"><img src="reports/figures/learning_curve_logreg.png" width="55%" /></p>

### 4. Gradient boosting and tuning
LightGBM and CatBoost were tuned with **Optuna**. The best configurations consistently favoured **shallow, heavily regularised trees** (depth 4–5), as you'd expect with a noisy synthetic target. Bagging test predictions across the 5 fold models and blending LightGBM with CatBoost added small but consistent gains.

### 5. Final model: Ridge-stacked fusion ensemble
* **7 base models** (2× CatBoost, 2× LightGBM, 3× XGBoost). Within each family the hyperparameters are shared, and **only the random seed changes**. This is a cheap way to decorrelate the trees without re-tuning.
* The stack's hyperparameters came from my own overnight tuning, which pushed the earlier Optuna results towards shallower, more regularised trees. The logs from that session weren't kept, so I re-validated the final parameters with 5-fold CV (see Results).
* **`StackingClassifier`** builds out-of-fold probabilities from each base model, so the meta-learner never sees in-sample predictions.
* **`RidgeClassifier` meta-learner**: the base predictions are highly collinear, and the L2 penalty keeps the combination weights stable.
* An honest note from the re-validation: a **simple average** of the three families scores the same as the Ridge meta-learner (0.955543 vs 0.955541). The gain comes from combining diverse models; Ridge's weighting adds stability rather than extra accuracy.
* Ridge returns decision scores rather than probabilities, so a **sigmoid** maps them to (0, 1). It's monotonic, so the ranking (and therefore AUC) is unchanged. It only makes the submission well-formed.

---

## Repository structure

```
├── notebooks/
│   └── heart-disease-s6e2.ipynb   # full analysis: EDA → features → models → stacking
├── src/
│   ├── features.py                # data loading, feature engineering, preprocessing
│   ├── train.py                   # reproduces the final stacked submission
│   └── validate.py                # 5-fold CV of the final stack's hyperparameters
├── reports/
│   ├── figures/                   # plots used in this README
│   └── validation_results.json    # output of src/validate.py
├── data/                          # competition CSVs (not committed, see data/README.md)
├── submissions/                   # generated submission files (not committed)
└── requirements.txt
```

## Reproducing

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data (see data/README.md)
kaggle competitions download -c playground-series-s6e2 -p data && unzip data/*.zip -d data

# 3a. Explore the full analysis
jupyter notebook notebooks/heart-disease-s6e2.ipynb

# 3b. Or train the final ensemble and write submissions/fusion_ridge_stack.csv
python -m src.train                      # full run
python -m src.train --holdout 0.2        # also report a hold-out ROC-AUC for the stack
python -m src.train --sample-frac 0.02   # ~2-minute smoke test

# 4. Re-validate the stack's hyperparameters (~15 minutes on an 8-core laptop)
python -m src.validate
```

The full stack trains 7 boosted models × 6 fits (5 CV folds + 1 final fit) on 630k rows. Expect a long run on a laptop: the three 9,750-tree XGBoost models dominate the training time.

## Takeaways
* **Clinical domain knowledge pays off** even with powerful models. A two-column ratio became a top-5 feature.
* **Trust CV, not the leaderboard.** One fixed CV scheme across all experiments made gains of ~0.0002 measurable and avoided overfitting to the public LB.
* **Diminishing returns are real.** Tuning plus ensembling added ~0.0003 AUC over a default CatBoost. That's worth it in a competition, but rarely in production.

## Next steps
* A full 7-model nested-CV score for the stack (`src/validate.py` covers one seed per family).
* Native categorical handling in CatBoost for `thallium`, `chest_pain_type`, etc.
* Augment training with the original UCI heart-disease data.

---

**Author:** Arasirwa William
