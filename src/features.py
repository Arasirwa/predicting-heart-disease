"""Data loading, clinical feature engineering and preprocessing.

Shared by the training script so the train and test sets always go through
exactly the same transformations.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "heart_disease"
ID_COL = "id"

NUM_COLS = ["age", "bp", "cholesterol", "max_hr", "st_depression", "hr_efficiency"]
CAT_COLS = [
    "sex",
    "chest_pain_type",
    "ekg_results",
    "slope_of_st",
    "number_of_vessels_fluro",
    "thallium",
    "bp_category",
]
BIN_COLS = ["fbs_over_120", "exercise_angina"]

# ACC/AHA blood-pressure categories (systolic, mmHg). Left-closed bins.
BP_BINS = [0, 90, 120, 130, 140, float("inf")]
BP_LABELS = ["low", "normal", "elevated", "high_stage_1", "high_stage_2"]


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names: 'Chest pain type' -> 'chest_pain_type'."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the clinical features used by every model.

    * hr_efficiency: achieved max heart rate relative to the age-predicted
      maximum (220 - age).
    * bp_category: systolic BP grouped into clinical stages. This smooths over
      the "digit preference" spikes at multiples of 10.
    """
    df = df.copy()
    df["hr_efficiency"] = df["max_hr"] / (220 - df["age"])
    df["bp_category"] = pd.cut(df["bp"], bins=BP_BINS, labels=BP_LABELS, right=False)
    return df


def load_split(path: Path) -> pd.DataFrame:
    """Read a competition CSV and apply column cleaning + feature engineering."""
    df = clean_columns(pd.read_csv(path))
    if TARGET in df.columns:
        df[TARGET] = df[TARGET].map({"Presence": 1, "Absence": 0})
    return add_features(df)


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features, one-hot encode categoricals, pass binaries through."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CAT_COLS),
            ("bin", "passthrough", BIN_COLS),
        ],
        remainder="drop",
    )


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Columns fed to the preprocessor (everything except id and target)."""
    return df[NUM_COLS + CAT_COLS + BIN_COLS]
