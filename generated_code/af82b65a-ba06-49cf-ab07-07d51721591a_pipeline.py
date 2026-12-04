
import os
import sys
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from lightgbm.sklearn import LGBMRegressor

warnings.filterwarnings("ignore")

# ============================================================
# 1. Configuration
# ============================================================

DATA_PATH = 'D:\\CodewithHarry\\LangGraph\\Chatbot\\processed_files\\af82b65a-ba06-49cf-ab07-07d51721591a.csv'
TARGET = 'charges'
PROBLEM_TYPE = 'Regression'
MODEL_PATH = "model.pkl"
RANDOM_STATE = 42
RARE_CATEGORY_FREQ = 0.01

FE_PLAN = {'drop_duplicates': True,
 'drop_columns': [],
 'datetime_columns': [],
 'cap_outlier_columns': ['bmi'],
 'log_transform_columns': ['bmi'],
 'rare_category_columns': [],
 'rare_min_frequency': 0.01,
 'scale_numeric': True,
 'interaction_pairs': [['age', 'bmi'],
                       ['bmi', 'children'],
                       ['age', 'children']],
 'balance_classes': False,
 'use_smote': False,
 'tune_hyperparameters': True,
 'feature_selection': True,
 'ensemble': True,
 'notes': 'Drop duplicate, cap and log‑transform BMI, scale numerics, create '
          'interactions among age, BMI, and children, and tune '
          'hyperparameters.'}
FEATURE_COLUMNS = ['age', 'gender', 'bmi', 'children', 'smoker', 'region']
SAMPLE_INPUT = {'age': 19,
 'gender': 'female',
 'bmi': 27.9,
 'children': 0.0,
 'smoker': 'yes',
 'region': 'southwest'}

# ============================================================
# 2. Feature-cleaning helpers
# ============================================================

class DataFrameCleaner(BaseEstimator, TransformerMixin):
    """
    The 'learning' feature-engineering steps. Fitted on TRAIN data only.

    - datetime columns -> year, month, day, dayofweek
    - interactions     -> product of two numeric columns
    - outlier capping  -> IQR fences learned on train
    - log transform    -> log1p
    - rare categories  -> grouped into "Other" (frequent set learned on train)
    """

    def __init__(self, datetime_cols=None, cap_cols=None, log_cols=None,
                 rare_cols=None, rare_min_freq=RARE_CATEGORY_FREQ,
                 interaction_pairs=None):
        self.datetime_cols = datetime_cols
        self.cap_cols = cap_cols
        self.log_cols = log_cols
        self.rare_cols = rare_cols
        self.rare_min_freq = rare_min_freq
        self.interaction_pairs = interaction_pairs

    def fit(self, X, y=None):
        self.bounds_ = {}
        for col in (self.cap_cols or []):
            if col in X.columns:
                s = pd.to_numeric(X[col], errors="coerce")
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                self.bounds_[col] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)

        self.frequent_ = {}
        for col in (self.rare_cols or []):
            if col in X.columns:
                freq = X[col].value_counts(normalize=True)
                self.frequent_[col] = set(freq[freq >= self.rare_min_freq].index)

        return self

    def transform(self, X):
        X = X.copy()

        for col in (self.datetime_cols or []):
            if col in X.columns:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed = pd.to_datetime(X[col], errors="coerce")
                X[f"{col}_year"] = parsed.dt.year
                X[f"{col}_month"] = parsed.dt.month
                X[f"{col}_day"] = parsed.dt.day
                X[f"{col}_dayofweek"] = parsed.dt.dayofweek
                X = X.drop(columns=[col])

        for a, b in (self.interaction_pairs or []):
            if a in X.columns and b in X.columns:
                X[f"{a}_x_{b}"] = (pd.to_numeric(X[a], errors="coerce")
                                   * pd.to_numeric(X[b], errors="coerce"))

        for col, (lower, upper) in self.bounds_.items():
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce").clip(lower, upper)

        for col in (self.log_cols or []):
            if col in X.columns:
                X[col] = np.log1p(pd.to_numeric(X[col], errors="coerce").clip(lower=0))

        for col, keep in self.frequent_.items():
            if col in X.columns:
                X[col] = X[col].where(X[col].isin(keep) | X[col].isna(), "Other")

        return X


def _build_cleaner(plan):
    return DataFrameCleaner(
        datetime_cols=plan.get("datetime_columns", []),
        cap_cols=plan.get("cap_outlier_columns", []),
        log_cols=plan.get("log_transform_columns", []),
        rare_cols=plan.get("rare_category_columns", []),
        rare_min_freq=plan.get("rare_min_frequency", RARE_CATEGORY_FREQ),
        interaction_pairs=plan.get("interaction_pairs", []),
    )


def build_preprocessor(X_train, plan):
    """
    Full UNFITTED preprocessing pipeline:
    cleaner -> (impute + optional scale numeric) + (impute + one-hot categorical)
    Call .fit() on train data only.
    """
    cleaner = _build_cleaner(plan)
    X_clean = clone(cleaner).fit(X_train).transform(X_train)

    numeric_cols = X_clean.select_dtypes(include="number").columns.tolist()
    categorical_cols = X_clean.select_dtypes(exclude="number").columns.tolist()

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if plan.get("scale_numeric", True):
        numeric_steps.append(("scaler", StandardScaler()))

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", SkPipeline(numeric_steps), numeric_cols))
    if categorical_cols:
        transformers.append((
            "categorical",
            SkPipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_cols,
        ))

    if not transformers:
        raise ValueError("No usable columns for preprocessing.")

    return SkPipeline([
        ("cleaner", cleaner),
        ("columns", ColumnTransformer(transformers, remainder="drop")),
    ])


# ============================================================
# 3. Load and prepare the dataset
# ============================================================

def load_data():
    """Read the dataset and apply the configured basic cleaning."""
    if not os.path.isfile(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. "
            "Pass its path as the first command-line argument."
        )

    extension = os.path.splitext(DATA_PATH)[1].lower()

    if extension == ".csv":
        df = pd.read_csv(DATA_PATH)
    elif extension in (".xlsx", ".xls"):
        df = pd.read_excel(DATA_PATH)
    else:
        raise ValueError("Supported formats are CSV and Excel.")

    if TARGET not in df.columns:
        raise ValueError(f"Target column {TARGET!r} was not found.")

    df = df.dropna(subset=[TARGET]).copy()

    if FE_PLAN.get("drop_duplicates", False):
        df = df.drop_duplicates()

    for item in FE_PLAN.get("drop_columns", []):
        column = item.get("column") if isinstance(item, dict) else item
        if column in df.columns and column != TARGET:
            df = df.drop(columns=[column])

    df = df.dropna(axis=1, how="all")

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Required feature columns are missing: {missing_features}")

    if PROBLEM_TYPE == "Regression":
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        df = df.dropna(subset=[TARGET])

    if df.empty:
        raise ValueError("No usable rows remain after cleaning.")

    return df


# ============================================================
# 4. Train, evaluate and save the model
# ============================================================

def train_and_save():
    """Train the selected model and save the complete pipeline."""
    df = load_data()

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].copy()

    # Classification: models need numeric labels 0..n-1
    label_encoder = None
    if PROBLEM_TYPE == "Classification":
        label_encoder = LabelEncoder().fit(y.astype(str))
        y = pd.Series(label_encoder.transform(y.astype(str)), index=y.index)

    stratify_values = None
    if PROBLEM_TYPE == "Classification":
        class_counts = y.value_counts()
        if len(df) >= 10 and len(class_counts) > 1 and class_counts.min() >= 2:
            stratify_values = y

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify_values,
    )

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train, FE_PLAN)),
        ("model", LGBMRegressor(**{'boosting_type': 'gbdt', 'class_weight': None, 'colsample_bytree': 1.0, 'importance_type': 'split', 'learning_rate': 0.03, 'max_depth': 3, 'min_child_samples': 20, 'min_child_weight': 0.001, 'min_split_gain': 0.0, 'n_estimators': 100, 'n_jobs': 5, 'num_leaves': 31, 'objective': None, 'random_state': 42, 'reg_alpha': 0.0, 'reg_lambda': 0.0, 'subsample': 1.0, 'subsample_for_bin': 200000, 'subsample_freq': 0})),
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    print("\nModel evaluation")
    print("----------------")

    if PROBLEM_TYPE == "Classification":
        print("Accuracy:", accuracy_score(y_test, predictions))
        print(
            "Weighted F1:",
            f1_score(y_test, predictions, average="weighted", zero_division=0),
        )
    else:
        print("MAE:", mean_absolute_error(y_test, predictions))
        print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
        print("R2:", r2_score(y_test, predictions))

    artifact = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET,
        "problem_type": PROBLEM_TYPE,
        "label_encoder": label_encoder,
    }

    # This file is the saved (pickled) model and can be shared and loaded later.
    joblib.dump(artifact, MODEL_PATH)
    print(f"\nModel saved to: {os.path.abspath(MODEL_PATH)}")

    return artifact


# ============================================================
# 5. Predict from new input
# ============================================================

def predict(input_data, model_path=MODEL_PATH):
    """Load the saved pipeline and predict for one input row."""
    if not isinstance(input_data, dict):
        raise TypeError("input_data must be a dictionary.")

    artifact = joblib.load(model_path)
    required_columns = artifact["feature_columns"]

    missing = [c for c in required_columns if c not in input_data]
    extra = [c for c in input_data if c not in required_columns]

    if missing or extra:
        raise ValueError(f"Missing columns: {missing}. Unexpected columns: {extra}.")

    input_df = pd.DataFrame(
        [[input_data[column] for column in required_columns]],
        columns=required_columns,
    )

    result = artifact["pipeline"].predict(input_df)[0]

    label_encoder = artifact.get("label_encoder")
    if label_encoder is not None:
        result = label_encoder.inverse_transform([int(result)])[0]

    return result.item() if hasattr(result, "item") else result


# ============================================================
# 6. Run the script directly
# ============================================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        DATA_PATH = sys.argv[1]

    train_and_save()
    prediction = predict(SAMPLE_INPUT)
    print("\nSample prediction:", prediction)
