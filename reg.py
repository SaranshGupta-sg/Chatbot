
import os
import re  # regular expressions
import json
import inspect
import pprint
import warnings
import importlib

import numpy as np
import pandas as pd
import joblib  # saves and loads Python objects

from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Base classes for custom scikit-learn estimators and transformers
from sklearn.base import (BaseEstimator, TransformerMixin, clone, RegressorMixin, ClassifierMixin)
# ColumnTransformer applies different preprocessing to different columns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer  # fills missing values
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold, RandomizedSearchCV)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.linear_model import LinearRegression, LogisticRegression
# Stacking combines the predictions of several models
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, StackingClassifier, StackingRegressor)
from sklearn.feature_selection import SelectFromModel
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor 

# Optional boosters (code works without them)
try:
    from xgboost import XGBRegressor, XGBClassifier
except ImportError:
    XGBRegressor = XGBClassifier = None
try:
    from lightgbm import LGBMRegressor, LGBMClassifier
except ImportError:
    LGBMRegressor = LGBMClassifier = None

# SMOTE (Synthetic Minority Over-sampling Technique)
from sklearn.pipeline import Pipeline as SkPipeline  # always the sklearn Pipeline

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE # Synthetic Minority Over-sampling Technique
    HAS_IMBLEARN = True
except ImportError:
    ImbPipeline = None
    SMOTE = None
    HAS_IMBLEARN = False


# 1. CONFIG

# load_dotenv() loads the Groq API key from .env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

from groq import RateLimitError

# Groq models in priority order
MODEL_CHAIN = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
]

_models = [
    ChatGroq(model=name, api_key=GROQ_API_KEY, max_retries=3, temperature=0)
    for name in MODEL_CHAIN
]

# On a rate limit (429), the next model is used
# with_fallbacks(): on a rate limit, try the next model
llm = _models[0].with_fallbacks(_models[1:], exceptions_to_handle=(RateLimitError,))

# Fixed seed so results can be repeated
RANDOM_STATE = 42

# Thresholds used when flagging problems in EDA
SKEW_THRESHOLD = 1.0          # |skewness| above this = skewed
OUTLIER_PCT_THRESHOLD = 1.0   # % of rows outside IQR fences
HIGH_MISSING_PCT = 30.0
RARE_CATEGORY_FREQ = 0.01     # categories below 1% are "rare"
HIGH_CARDINALITY = 50

ALLOWED_PREFIXES = ("sklearn.", "xgboost.", "lightgbm.", "catboost.")

# Everything the chatbot is able to SUGGEST is also something the code can RUN.
# To teach the bot a new trick: add it here + validate_fe_plan + train_models.
# Improvements the bot can suggest and apply
IMPROVEMENT_ACTIONS = {
    "balance_classes":       "true/false - class-balanced sample weights (Classification)",
    "use_smote":             "true/false - SMOTE oversampling inside training (Classification)",
    "interaction_pairs":     "list of [numeric_col_a, numeric_col_b] to multiply (max 4)",
    "tune_hyperparameters":  "true/false - randomized search CV on the best model",
    "feature_selection":     "true/false - keep only features above median importance",
    "ensemble":              "true/false - stack the top 3 models",
    "cap_outlier_columns":   "list of numeric columns to cap",
    "log_transform_columns": "list of non-negative skewed numeric columns",
    "drop_columns":          "list of {column, reason}",
    "scale_numeric":         "true/false",
}

BOOL_ACTIONS = {"balance_classes", "use_smote", "tune_hyperparameters",
                "feature_selection", "ensemble", "scale_numeric"}

# Hyperparameter values tried during tuning
_RF_SPACE = {"n_estimators": [200, 400, 600], "max_depth": [None, 5, 10, 20], "min_samples_leaf": [1, 2, 5]}
_GB_SPACE = {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.1, 0.2], "max_depth": [2, 3, 4], "subsample": [0.7, 1.0]}
_XGB_SPACE = {"n_estimators": [100, 300, 500], "max_depth": [3, 5, 7], "learning_rate": [0.03, 0.1, 0.2], "subsample": [0.7, 1.0]}
_LGBM_SPACE = {"n_estimators": [100, 300, 500], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.1], "min_child_samples": [5, 10, 20]}
_TREE_SPACE = {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 2, 5, 10]}
_LOGREG_SPACE = {"C": [0.01, 0.1, 1.0, 10.0, 100.0]}
_CAT_SPACE = {"iterations": [200, 400, 600], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1], "l2_leaf_reg": [1, 3, 5, 7]}

# One dict for BOTH problem types (keyed by estimator class name)
DEFAULT_SEARCH_SPACES = {
    # Regression
    "LinearRegression": {},
    "DecisionTreeRegressor": _TREE_SPACE,
    "RandomForestRegressor": _RF_SPACE,
    "XGBRegressor": _XGB_SPACE,
    "CatBoostRegressor": _CAT_SPACE,
    # Classification
    "LogisticRegression": _LOGREG_SPACE,
    "RandomForestClassifier": _RF_SPACE,
    "GradientBoostingClassifier": _GB_SPACE,
    "XGBClassifier": _XGB_SPACE,
    "LGBMClassifier": _LGBM_SPACE,
    "CatBoostClassifier": _CAT_SPACE,
    "GradientBoostingRegressor": _GB_SPACE,
    "LGBMRegressor": _LGBM_SPACE,
}

# Default models, tried automatically next to the LLM-chosen ones
# Default models for comparison
DEFAULT_MODEL_FACTORIES = {
    "Regression": {
        "LinearRegression": lambda: LinearRegression(),
        "DecisionTreeRegressor": lambda: DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "RandomForestRegressor": lambda: RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    },
    
    "Classification": {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForestClassifier": lambda: RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoostingClassifier": lambda: GradientBoostingClassifier(random_state=RANDOM_STATE),
    },
}

if XGBRegressor is not None:
    DEFAULT_MODEL_FACTORIES["Regression"]["XGBRegressor"] = lambda: XGBRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    DEFAULT_MODEL_FACTORIES["Classification"]["XGBClassifier"] = lambda: XGBClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    
if LGBMRegressor is not None:
    DEFAULT_MODEL_FACTORIES["Regression"]["LGBMRegressor"] = lambda: LGBMRegressor(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    DEFAULT_MODEL_FACTORIES["Classification"]["LGBMClassifier"] = lambda: LGBMClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)


# Lists the default models for a problem type
def get_default_specs(problem_type):
    return [{"name": n, "source": "default", "params": {}}
            for n in DEFAULT_MODEL_FACTORIES.get(problem_type, {})]


# Adds default models to the LLM's choices
def merge_default_specs(model_specs, problem_type):
    """LLM-chosen models first, then defaults it didn't already pick."""
    seen = {str(s.get("name")).lower() for s in model_specs}
    return list(model_specs) + [s for s in get_default_specs(problem_type)
                                if s["name"].lower() not in seen]


# Creates a model object from its description
def build_any_model(spec, problem_type):
    """Default specs build from the factories; everything else goes to build_model."""
    if spec.get("source") == "default":
        est = DEFAULT_MODEL_FACTORIES[problem_type][spec["name"]]()
        if spec.get("params"):
            est.set_params(**spec["params"])
        return est
    return build_model(spec, problem_type)


# 2. SMALL HELPERS

# Makes numbers safe to save (NaN becomes None)
def _num(value, digits=4):
    """Convert numpy/pandas numbers to plain floats (NaN -> None)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(value) or np.isinf(value):
        return None
    return round(value, digits)


# Converts NumPy values to Python values
def _py(v):
    return v.item() if hasattr(v, "item") else v


# First rows of a table as a list
def records(df, n=5):
    """First n rows as JSON-safe list of dicts."""
    return json.loads(df.head(n).to_json(orient="records", date_format="iso"))


# parse_json_response(): reads JSON from an LLM reply
def parse_json_response(response):
    """Parse JSON from an LLM reply, even if wrapped in ``` fences."""
    text = str(response).strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError("The AI did not return valid JSON.")



# llm_json(): asks the LLM for JSON and retries on failure
def llm_json(prompt, retries=2):
    """Call the LLM and parse a valid JSON response."""

    last_error = None

    for attempt in range(retries + 1):
        try:
            # Request JSON mode for this call only
            response = llm.bind(
                response_format={"type": "json_object"}
            ).invoke(
                prompt + """
                IMPORTANT:
                - Return one valid JSON object only.
                - Do not include Markdown code fences.
                - Do not include explanations outside JSON.
                - Use double quotes for all JSON keys and string values.
                - Do not add trailing commas.
                """
            )

            raw_response = response.content

            return parse_json_response(raw_response)

        except Exception as error:
            last_error = error
            print(f"[LLM JSON ERROR - Attempt {attempt + 1}]: {error}")

    raise ValueError(
        f"LLM did not return valid JSON after {retries + 1} attempts: {last_error}"
    )



# llm_text(): asks the LLM for plain text
def llm_text(prompt):
    return str(llm.invoke(prompt).content).strip()


# 3. LOAD DATA

# load_dataframe(): reads CSV or Excel with pandas
def load_dataframe(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    lower = file_path.lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif lower.endswith((".xls", ".xlsx")):
        df = pd.read_excel(file_path)
    else:
        raise ValueError("Only CSV and Excel files are supported.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    return df


# Loads data and removes rows with no target
def _load_with_target(file_path, target):
    df = load_dataframe(file_path)

    if target not in df.columns:
        raise ValueError(
            f"Target '{target}' not found. Available columns: {df.columns.tolist()}"
        )

    df = df.dropna(subset=[target]).copy()

    if df.empty:
        raise ValueError("No rows with a valid target value.")

    return df


# 4. PROBLEM TYPE

# ask_problem_type(): the LLM decides Regression or Classification
def ask_problem_type(file_path, target):
    """LLM decides Regression/Classification. Code validates the answer."""
    df = _load_with_target(file_path, target)

    if df[target].nunique() < 2:
        raise ValueError(f"Target '{target}' must have at least 2 unique values.")

    top_values = df[target].value_counts().head(10)

    target_info = {
        "name": target,
        "data_type": str(df[target].dtype),
        "unique_values": int(df[target].nunique()),
        "rows": int(len(df)),
        "top_values": {str(k): int(v) for k, v in top_values.items()},
        "sample_values": [str(v) for v in df[target].head(10).tolist()],
    }

    prompt = f"""
    You are an ML task identification assistant.

    Target column info:
    {json.dumps(target_info, default=str)}

    Other columns and dtypes:
    {json.dumps({c: str(t) for c, t in df.dtypes.items()})}

    Decide whether this is a Regression or a Classification problem, using the
    meaning of the target, its data type and its values.

    Return valid JSON only:
    {{
    "problem_type": "Classification",
    "reason": "2-3 sentences explaining why you chose this problem type"
    }}
    """

    data = llm_json(prompt)

    problem = str(data.get("problem_type", "")).strip().title()
    if problem not in ("Regression", "Classification"):
        raise ValueError(f"Invalid problem type from LLM: {problem}")

    return {
        "problem_type": problem,
        "problem_reason": str(data.get("reason", "")),
    }


# 5. EDA

# Checks whether a text column holds dates
def _looks_like_datetime(series):
    """True if an object column mostly parses as dates."""
    values = series.dropna().astype(str).head(200)
    if len(values) == 0:
        return False

    # must look like 2024-01-31, 31/01/2024, 10:30 etc., not plain words/numbers
    pattern = re.compile(r"\d{1,4}[-/.:]\d{1,2}")
    if values.map(lambda v: bool(pattern.search(v))).mean() < 0.8:
        return False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, errors="coerce")

    return parsed.notna().mean() >= 0.8


# compute_eda_stats(): missing values, skewness, outliers, duplicates
def compute_eda_stats(file_path, target):
    """Facts about the data: missing, skew, outliers, duplicates, etc."""
    df = _load_with_target(file_path, target)
    features = df.drop(columns=[target])
    rows = len(df)

    numeric_cols = features.select_dtypes(include="number").columns.tolist()
    object_cols = features.select_dtypes(exclude="number").columns.tolist()

    # ---- missing values
    missing = {}
    for col in features.columns:
        count = int(features[col].isna().sum())
        if count:
            missing[col] = {"count": count, "percent": _num(100 * count / rows, 2)}

    # ---- numeric columns: skew + IQR outliers
    numeric_stats = {}
    for col in numeric_cols:
        s = features[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0

        numeric_stats[col] = {
            "min": _num(s.min()),
            "max": _num(s.max()),
            "mean": _num(s.mean()),
            "median": _num(s.median()),
            "std": _num(s.std()),
            "skewness": _num(s.skew()),
            "outlier_count": outliers,
            "outlier_percent": _num(100 * outliers / len(s), 2),
            "unique_values": int(s.nunique()),
        }

    # ---- categorical / text columns
    categorical_stats = {}
    datetime_candidates = []
    for col in object_cols:
        s = features[col].dropna()
        freq = s.value_counts(normalize=True)
        rare = int((freq < RARE_CATEGORY_FREQ).sum())
        categorical_stats[col] = {
            "unique_values": int(s.nunique()),
            "top_values": {str(k): int(v) for k, v in s.value_counts().head(5).items()},
            "rare_category_count": rare,
        }
        if _looks_like_datetime(features[col]):
            datetime_candidates.append(col)

    # ---- structural problems
    constant_columns = [c for c in features.columns if features[c].nunique(dropna=True) <= 1]

    id_like_columns = [
        c for c in features.columns
        if rows > 20
        and features[c].nunique(dropna=True) == rows
        and not pd.api.types.is_float_dtype(features[c])
    ]

    flags = {
        "skewed_columns": [
            c for c, st in numeric_stats.items()
            if st["skewness"] is not None and abs(st["skewness"]) > SKEW_THRESHOLD
        ],
        "outlier_columns": [
            c for c, st in numeric_stats.items()
            if st["outlier_percent"] is not None
            and st["outlier_percent"] > OUTLIER_PCT_THRESHOLD
        ],
        "high_missing_columns": [
            c for c, m in missing.items() if m["percent"] >= HIGH_MISSING_PCT
        ],
        "constant_columns": constant_columns,
        "id_like_columns": id_like_columns,
        "datetime_candidates": datetime_candidates,
        "high_cardinality_columns": [
            c for c, st in categorical_stats.items()
            if st["unique_values"] > HIGH_CARDINALITY
        ],
        "rare_category_columns": [
            c for c, st in categorical_stats.items()
            if st["rare_category_count"] > 0 and c not in datetime_candidates
        ],
    }

    return {
        "rows": int(rows),
        "columns_count": int(df.shape[1]),
        "target": target,
        "feature_columns": features.columns.tolist(),
        "numeric_columns": numeric_cols,
        "categorical_columns": object_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": missing,
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "flags": flags,
        "sample_records": records(df, 5),
    }


# Shorter statistics to save LLM tokens
def compact_eda(eda_stats):
    """Small version of eda_stats for LLM prompts (saves tokens)."""
    return {
        "rows": eda_stats["rows"],
        "target": eda_stats["target"],
        "feature_columns": eda_stats["feature_columns"],
        "duplicate_rows": eda_stats["duplicate_rows"],
        "missing_values": eda_stats["missing_values"],
        "flags": eda_stats["flags"],
        "numeric": {
            c: {"min": s["min"], "skew": s["skewness"], "outlier_pct": s["outlier_percent"]}
            for c, s in eda_stats["numeric_stats"].items()
        },
        "categorical": {
            c: {"unique": s["unique_values"], "rare": s["rare_category_count"]}
            for c, s in eda_stats["categorical_stats"].items()
        },
    }


# ask_eda_report(): the LLM writes the EDA report
def ask_eda_report(eda_stats, problem_type):
    """LLM writes the anomaly report from the computed stats."""
    prompt = f"""
    You are a data analyst. Below are statistics computed from a dataset
    (problem type: {problem_type}).

    {json.dumps(compact_eda(eda_stats), default=str)}

    Write a short EDA report in Markdown for a student. Use ONLY the numbers
    given above. Cover:
    1. **Outliers** - which columns and how many rows
    2. **Skewed data** - which columns and the skewness values
    3. **Missing values (NA)** - which columns and how much
    4. **Other issues** - duplicates, constant columns, ID-like columns,
    datetime columns, rare categories, high-cardinality columns

    If a category has no problems, say "none found". Keep it concise.
    End with one sentence saying that feature scaling / engineering is
    recommended or not.
    """
    return llm_text(prompt)


# 6. FEATURE ENGINEERING

# Rule-based plan if the LLM fails
def default_fe_plan(eda_stats):
    """Rule-based plan. Used when the LLM plan fails."""
    flags = eda_stats["flags"]
    skewed = [
        c for c in flags["skewed_columns"]
        if (eda_stats["numeric_stats"][c]["min"] or 0) >= 0
    ]
    plan = {
        "drop_duplicates": eda_stats["duplicate_rows"] > 0,
        "drop_columns": [
            {"column": c, "reason": "constant column"} for c in flags["constant_columns"]
        ] + [
            {"column": c, "reason": "ID-like column"} for c in flags["id_like_columns"]
        ],
        "datetime_columns": flags["datetime_candidates"],
        "cap_outlier_columns": flags["outlier_columns"],
        "log_transform_columns": skewed,
        "rare_category_columns": flags["rare_category_columns"],
        "rare_min_frequency": RARE_CATEGORY_FREQ,
        "scale_numeric": True,
        "notes": "Rule-based default plan.",
    }
    return validate_fe_plan(plan, eda_stats)


# validate_fe_plan(): keeps only valid steps and real columns
def validate_fe_plan(plan, eda_stats):
    """Keep only operations that are valid for the real columns."""
    features = set(eda_stats["feature_columns"])
    numeric = set(eda_stats["numeric_columns"])
    categorical = set(eda_stats["categorical_columns"])
    datetime_ok = set(eda_stats["flags"]["datetime_candidates"])
    stats = eda_stats["numeric_stats"]

    def only(cols, allowed):
        cols = cols if isinstance(cols, list) else []
        return list(dict.fromkeys(c for c in cols if isinstance(c, str) and c in allowed))

    drop_columns = []
    seen = set()
    for item in plan.get("drop_columns", []) or []:
        if isinstance(item, str):
            item = {"column": item, "reason": ""}
        if (
            isinstance(item, dict)
            and isinstance(item.get("column"), str)
            and item["column"] in features
            and item["column"] not in seen
        ):
            seen.add(item["column"])
            drop_columns.append({
                "column": item["column"],
                "reason": str(item.get("reason", "")),
            })
    dropped = {d["column"] for d in drop_columns}

    datetime_cols = [c for c in only(plan.get("datetime_columns"), datetime_ok) if c not in dropped]
    cap_cols = [c for c in only(plan.get("cap_outlier_columns"), numeric) if c not in dropped]
    # log1p needs non-negative values
    log_cols = [
        c for c in only(plan.get("log_transform_columns"), numeric)
        if c not in dropped and (stats.get(c, {}).get("min") or 0) >= 0
    ]
    rare_cols = [
        c for c in only(plan.get("rare_category_columns"), categorical)
        if c not in dropped and c not in datetime_cols
    ]

    try:
        rare_freq = float(plan.get("rare_min_frequency", RARE_CATEGORY_FREQ))
        if not 0 < rare_freq < 0.5:
            rare_freq = RARE_CATEGORY_FREQ
    except (TypeError, ValueError):
        rare_freq = RARE_CATEGORY_FREQ

    # interaction features: only numeric pairs, max 4, no duplicates
    pairs = []
    for p in plan.get("interaction_pairs") or []:
        if (
            isinstance(p, (list, tuple))
            and len(p) == 2
            and isinstance(p[0], str)
            and isinstance(p[1], str)
            and p[0] in numeric
            and p[1] in numeric
            and p[0] != p[1]
            and p[0] not in dropped
            and p[1] not in dropped
            and [p[0], p[1]] not in pairs
            and [p[1], p[0]] not in pairs
        ):
            pairs.append([p[0], p[1]])
    pairs = pairs[:4]

    return {
        "drop_duplicates": bool(plan.get("drop_duplicates", False)),
        "drop_columns": drop_columns,
        "datetime_columns": datetime_cols,
        "cap_outlier_columns": cap_cols,
        "log_transform_columns": log_cols,
        "rare_category_columns": rare_cols,
        "rare_min_frequency": rare_freq,
        "scale_numeric": bool(plan.get("scale_numeric", True)),
        "interaction_pairs": pairs,
        "balance_classes": bool(plan.get("balance_classes", False)),
        "use_smote": bool(plan.get("use_smote", False)),
        "tune_hyperparameters": bool(plan.get("tune_hyperparameters", False)),
        "feature_selection": bool(plan.get("feature_selection", False)),
        "ensemble": bool(plan.get("ensemble", False)),
        "notes": str(plan.get("notes", "")),
    }


# ask_fe_plan(): the LLM creates or revises the plan
def ask_fe_plan(eda_stats, eda_report, problem_type, user_feedback="",
                previous_plan=None, chat_context=""):
    """
    LLM builds the feature-engineering plan.
    If the user gave feedback, pass it with the previous plan and the LLM
    revises the plan. `chat_context` = last few chat messages, so that
    "implement the above suggestions" makes sense to the LLM.
    Missing values are ALWAYS imputed inside the training pipeline.
    """
    prompt = f"""
    You are a feature engineering assistant. Problem type: {problem_type}.

    EDA statistics:
    {json.dumps(compact_eda(eda_stats), default=str)}

    EDA report:
    {eda_report}

    Previous plan (may be empty):
    {json.dumps(previous_plan) if previous_plan else "none"}

    Recent conversation (may contain suggestions the user wants applied):
    {chat_context or "none"}

    User feedback (may be empty):
    {user_feedback or "none"}

    Build a feature engineering plan. You may ONLY use these operations and
    ONLY real feature column names:

    - drop_duplicates: true/false
    - drop_columns: constant columns, ID-like columns, columns with almost no information
    - datetime_columns: columns to expand into year/month/day/dayofweek
    - cap_outlier_columns: numeric columns whose outliers should be capped (IQR fences)
    - log_transform_columns: skewed numeric columns with no negative values
    - rare_category_columns: categorical columns whose rare categories become "Other"
    - rare_min_frequency: e.g. 0.01
    - scale_numeric: true/false (standardization)
    - interaction_pairs: list of [numeric_col_a, numeric_col_b] pairs to multiply (max 4)
    - balance_classes: true/false (class-balanced sample weights during training)
    - use_smote: true/false (SMOTE oversampling during training, Classification only)
    - tune_hyperparameters: true/false (randomized search CV for the best model)
    - feature_selection: true/false (keep only important features)
    - ensemble: true/false (stack the top 3 models)

    If the user asks to apply earlier suggestions, read the recent conversation and
    enable the matching operations.
    If the user asks for something not in this list, pick the closest supported
    operation and say so in "notes".
    The new plan MUST differ from the previous plan when the user asks for changes.
    Follow the user's feedback strictly. Do not touch the target column.

    Return valid JSON only:
    {{
    "drop_duplicates": true,
    "drop_columns": [{{"column": "col", "reason": "why"}}],
    "datetime_columns": [],
    "cap_outlier_columns": [],
    "log_transform_columns": [],
    "rare_category_columns": [],
    "rare_min_frequency": 0.01,
    "scale_numeric": true,
    "interaction_pairs": [],
    "balance_classes": false,
    "use_smote": false,
    "tune_hyperparameters": false,
    "feature_selection": false,
    "ensemble": false,
    "notes": "one or two sentences explaining the plan"
    }}
    """
    try:
        plan = validate_fe_plan(llm_json(prompt), eda_stats)
    except Exception:
        plan = default_fe_plan(eda_stats)
        plan["notes"] = "LLM plan failed, so a rule-based plan is used."

    return plan


# IMPROVEMENT SUGGESTIONS (advice that can really be implemented)


# The LLM explains the scores and suggests improvements
def ask_improvement_suggestions(problem_type, train_result, eda_stats, plan, user_question=""):
    """
    Diagnosis + suggestions. Every suggestion must be an action from
    IMPROVEMENT_ACTIONS, so apply_suggestions() can execute it.
    """

    facts = {
        "problem_type": problem_type,
        "best_model": train_result["best_model_name"],
        "test_metrics": train_result["evaluation_metrics"],
        "cv_results": [
            {
                "model": r["model"],
                "metrics": r["metrics"]
            }
            for r in train_result["model_results"]
        ],
        "majority_baseline_accuracy": train_result.get("baseline"),
        "class_counts_train": train_result["split_info"].get("train_class_counts"),
        "current_plan": plan,
        "eda": compact_eda(eda_stats),
    }

    prompt = f"""
    You are a data science mentor. Explain why the model performance is low
    and suggest practical improvements based on the provided dataset.

    FACTS (use only these numbers, never invent baselines or limits):
    {json.dumps(facts, default=str)}

    User question: {user_question or "none"}

    Be honest:
    - If the target is difficult to predict using available features, explain why.
    - If a feature leaks the target, mention it.
    - Do not invent dataset information or performance metrics.
    - Base your diagnosis on the actual facts provided.

    Every suggestion MUST use one of these actions.
    Do not suggest actions outside this list:

    {json.dumps(IMPROVEMENT_ACTIONS, indent=2)}

    Only use real feature column names from the provided facts.

    Return exactly this JSON structure:

    {{
        "diagnosis": "Explain the actual model performance using the provided facts.",
        "suggestions": [
            {{
                "action": "tune_hyperparameters",
                "value": true,
                "why": "Explain why this action may help."
            }}
        ]
    }}

    Rules:
    1. Return a valid JSON object only.
    2. Do not include Markdown code fences.
    3. Do not write anything before or after the JSON.
    4. Use only actions from the provided IMPROVEMENT_ACTIONS.
    5. The suggestions value must always be a list.
    6. If no improvement is justified, return an empty list.
    7. Do not invent feature names, metrics, or statistics.
    8. Keep the diagnosis concise and specific to this dataset.
    """

    data = llm_json(prompt)

    clean = [
        suggestion
        for suggestion in data.get("suggestions", [])
        if (
            isinstance(suggestion, dict)
            and suggestion.get("action") in IMPROVEMENT_ACTIONS
        )
    ]

    return {
        "diagnosis": str(data.get("diagnosis", "")),
        "suggestions": clean
    }
    
    
# Merges the suggestions into the plan
def apply_suggestions(plan, suggestions, eda_stats):
    """Safely merge only valid improvement suggestions into the FE plan."""

    new = json.loads(json.dumps(plan))

    for s in suggestions:
        if not isinstance(s, dict):
            continue

        action = s.get("action")
        value = s.get("value")

        if action not in IMPROVEMENT_ACTIONS:
            continue

        # Boolean actions
        if action in BOOL_ACTIONS:

            if isinstance(value, bool):
                new[action] = value

            elif isinstance(value, str):
                normalized = value.strip().lower()

                if normalized in ("true", "yes", "1"):
                    new[action] = True

                elif normalized in ("false", "no", "0"):
                    new[action] = False

            continue

        # List-based actions
        if not isinstance(value, list):
            continue

        current = new.get(action)

        if not isinstance(current, list):
            current = []

        if action == "drop_columns":

            existing = {
                item.get("column")
                for item in current
                if isinstance(item, dict)
            }

            for item in value:
                if isinstance(item, dict):
                    column = item.get("column")

                    if isinstance(column, str) and column not in existing:
                        current.append(item)
                        existing.add(column)

        elif action == "interaction_pairs":

            for pair in value:
                if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and isinstance(pair[0], str)
                    and isinstance(pair[1], str)
                ):
                    if pair[0] == pair[1]:
                        continue

                    if not any(
                        set(existing_pair) == set(pair)
                        for existing_pair in current
                        if isinstance(existing_pair, (list, tuple))
                        and len(existing_pair) == 2
                    ):
                        current.append(list(pair))

        else:
            for item in value:
                if isinstance(item, str) and item not in current:
                    current.append(item)

        new[action] = current

    return validate_fe_plan(new, eda_stats)


# 7. APPLY FEATURE ENGINEERING

# DataFrameCleaner: custom transformer; fit() learns from data, transform() applies changes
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


# Creates the cleaner from the plan
def _build_cleaner(plan):
    return DataFrameCleaner(
        datetime_cols=plan.get("datetime_columns", []),
        cap_cols=plan.get("cap_outlier_columns", []),
        log_cols=plan.get("log_transform_columns", []),
        rare_cols=plan.get("rare_category_columns", []),
        rare_min_freq=plan.get("rare_min_frequency", RARE_CATEGORY_FREQ),
        interaction_pairs=plan.get("interaction_pairs", []),
    )


# build_preprocessor(): imputing, scaling and one-hot encoding with ColumnTransformer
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


# apply_fe_plan(): removes duplicates and columns, saves the data, previews other changes
def apply_fe_plan(file_path, target, plan, output_path):
    """
    Apply the SAFE steps (duplicates, dropped columns) and save the result.
    Also builds a preview of what the data looks like after the learning
    steps (caps, log, rare, datetime, interactions). The preview is fitted on
    the whole data ONLY for display. Real training refits everything on train data.
    """
    df = _load_with_target(file_path, target)
    rows_before, cols_before = df.shape
    changes = []

    duplicates_removed = 0
    if plan.get("drop_duplicates"):
        duplicates_removed = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()
        if duplicates_removed:
            changes.append(f"Removed {duplicates_removed} duplicate rows.")

    dropped = [d["column"] for d in plan.get("drop_columns", []) if d["column"] in df.columns]
    if dropped:
        df = df.drop(columns=dropped)
        for item in plan["drop_columns"]:
            if item["column"] in dropped:
                changes.append(f"Dropped column `{item['column']}` ({item['reason'] or 'not useful'}).")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    # ---- preview of learned steps (display only)
    features = df.drop(columns=[target])
    preview_features = _build_cleaner(plan).fit(features).transform(features)

    for col in plan.get("datetime_columns", []):
        changes.append(f"Expanded datetime column `{col}` into year, month, day, dayofweek.")

    skew_before_after = {}
    for col in plan.get("cap_outlier_columns", []) + plan.get("log_transform_columns", []):
        if col in features.columns and col in preview_features.columns:
            before = pd.to_numeric(features[col], errors="coerce").skew()
            after = pd.to_numeric(preview_features[col], errors="coerce").skew()
            skew_before_after[col] = {"before": _num(before), "after": _num(after)}

    for col in plan.get("cap_outlier_columns", []):
        changes.append(f"Capped outliers in `{col}` using IQR fences.")
    for col in plan.get("log_transform_columns", []):
        changes.append(f"Applied log transform to skewed column `{col}`.")
    for col in plan.get("rare_category_columns", []):
        changes.append(f"Grouped rare categories of `{col}` into 'Other'.")
    for a, b in plan.get("interaction_pairs", []):
        changes.append(f"Created interaction feature `{a}_x_{b}`.")

    if plan.get("use_smote"):
        if HAS_IMBLEARN:
            changes.append("Training will use SMOTE oversampling (only on training folds).")
        else:
            changes.append("SMOTE requested but imbalanced-learn is not installed "
                           "(pip install imbalanced-learn), so it will be skipped.")
    elif plan.get("balance_classes"):
        changes.append("Training will use class-balanced sample weights.")
    if plan.get("feature_selection"):
        changes.append("Only features above median importance will be kept.")
    if plan.get("tune_hyperparameters"):
        changes.append("Best model will be tuned with randomized search (cross-validation).")
    if plan.get("ensemble"):
        changes.append("A stacking ensemble of the top 3 models will be tried too.")

    changes.append("Missing values will be filled (median for numbers, most frequent for categories).")
    changes.append("Categorical columns will be one-hot encoded.")
    if plan.get("scale_numeric", True):
        changes.append("Numeric columns will be standardized (scaling).")

    preview_df = preview_features.copy()
    preview_df[target] = df[target].values

    return {
        "processed_file_path": output_path,
        "rows_before": int(rows_before),
        "rows_after": int(len(df)),
        "columns_before": int(cols_before),
        "columns_after": int(df.shape[1]),
        "changes": changes,
        "skew_before_after": skew_before_after,
        "preview_records": records(preview_df, 5),
        "before_records": records(_load_with_target(file_path, target), 5),
    }


# The LLM explains what changed and why
def ask_fe_explanation(plan, fe_result, eda_stats):
    """LLM explains what changed and why (reasoning shown to the user)."""
    prompt = f"""
You are a data science mentor. A feature engineering plan was applied.

Plan:
{json.dumps(plan, default=str)}

Result:
{json.dumps({k: v for k, v in fe_result.items() if k != "before_records"}, default=str)}

Original problems found in EDA:
{json.dumps(eda_stats["flags"], default=str)}

Write a short Markdown explanation:
- what was changed
- WHY each change helps the model
- how the data looks now compared to before (rows, columns, skewness)

Use only the facts above. Keep it concise.
"""
    return llm_text(prompt)


# 8. SPLIT


# split_data(): 80/20 split using train_test_split()
def split_data(file_path, target, problem_type, test_size=0.2):
    """
    Deterministic split (random_state fixed), so backend can call it again
    at training time and get exactly the same rows.
    Returns X_train, X_test, y_train, y_test, split_info (serializable).
    """
    df = _load_with_target(file_path, target)

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    if problem_type == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]

    X = X.dropna(axis=1, how="all")
    valid_rows = ~X.isna().all(axis=1)
    X, y = X.loc[valid_rows], y.loc[valid_rows]

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns found.")
    if len(X) < 5:
        raise ValueError("At least 5 usable rows are required.")

    stratify = None
    if problem_type == "Classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least 2 target classes.")
        counts = y.value_counts()
        if len(X) >= 10 and counts.min() >= 2:
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )

    split_info = {
        "total_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_count": int(X.shape[1]),
        "feature_columns": X.columns.tolist(),
        "shapes": {
            "X_train": list(X_train.shape),
            "X_test": list(X_test.shape),
            "y_train": list(y_train.shape),
            "y_test": list(y_test.shape),
        },
        "stratified": stratify is not None,
    }

    if problem_type == "Classification":
        split_info["train_class_counts"] = {str(k): int(v) for k, v in y_train.value_counts().items()}
        split_info["test_class_counts"] = {str(k): int(v) for k, v in y_test.value_counts().items()}

    return X_train, X_test, y_train, y_test, split_info


# 9. MODEL BUILDING (LLM decides, code validates)


# build_model(): safely imports and creates the model chosen by the LLM
def build_model(spec, problem_type):
    """Turn {"import_path": "...", "params": {...}} into a real model object."""
    path = str(spec.get("import_path", ""))
    if not path.startswith(ALLOWED_PREFIXES) or "." not in path:
        raise ValueError(f"Import path not allowed: {path}")

    module_name, class_name = path.rsplit(".", 1)
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except ImportError:
        raise ValueError(f"Library for {path} is not installed.")
    except AttributeError:
        raise ValueError(f"Class not found: {path}")

    try:
        model = cls()
    except Exception as error:
        raise ValueError(f"Could not create {class_name}: {error}")

    # CatBoost does not inherit the sklearn mixins, so also check the class name
    expected = RegressorMixin if problem_type == "Regression" else ClassifierMixin
    suffix = "Regressor" if problem_type == "Regression" else "Classifier"
    if not (isinstance(model, expected) or class_name.endswith(suffix)):
        raise ValueError(f"{class_name} is not a {problem_type} model.")

    valid_params = model.get_params()
    params = {k: v for k, v in (spec.get("params") or {}).items() if k in valid_params}
    if "random_state" in valid_params:
        params.setdefault("random_state", RANDOM_STATE)
    if path.startswith("catboost."):
        params.setdefault("verbose", 0)
        params.setdefault("allow_writing_files", False)

    try:
        model.set_params(**params)
    except Exception as error:
        raise ValueError(f"Invalid params for {class_name}: {error}")

    return model


# ask_model_candidates(): the LLM chooses which models to try
def ask_model_candidates(file_path, target, problem_type, user_instruction="", max_models=5):
    """LLM picks which models to try. Returns validated specs + any warnings."""
    df = _load_with_target(file_path, target)

    prompt = f"""
You are an ML engineer. Problem type: {problem_type}.
Dataset: {len(df)} rows, {df.shape[1] - 1} features.
Column dtypes: {json.dumps({c: str(t) for c, t in df.dtypes.items()})}

User instruction (may be empty): {user_instruction or "none"}

Choose up to {max_models} {problem_type} models suited for this dataset size
and data. You may use scikit-learn, xgboost, lightgbm or catboost.
Follow the user instruction STRICTLY: if the user names a model, use only
what they asked for; if the user excludes a model, never include it.

Return valid JSON only:
{{
  "models": [
    {{"name": "RandomForestRegressor",
      "import_path": "sklearn.ensemble.RandomForestRegressor",
      "params": {{"n_estimators": 200}},
      "reason": "short reason"}}
  ],
  "reason": "one sentence on the overall choice"
}}
"""
    data = llm_json(prompt)

    specs, warnings_list = [], []
    for item in data.get("models", []):
        if not isinstance(item, dict):
            continue
        try:
            build_model(item, problem_type)  # validation only
            specs.append({
                "name": str(item.get("name") or item["import_path"].rsplit(".", 1)[-1]),
                "import_path": item["import_path"],
                "params": item.get("params") or {},
                "reason": str(item.get("reason", "")),
            })
        except Exception as error:
            warnings_list.append(f"Skipped {item.get('name')}: {error}")

    if not specs:  # safe fallback
        fallback = (
            "sklearn.linear_model.LinearRegression" if problem_type == "Regression"
            else "sklearn.linear_model.LogisticRegression"
        )
        specs = [{"name": fallback.rsplit(".", 1)[-1], "import_path": fallback,
                  "params": {}, "reason": "Fallback model."}]

    return {"models": specs, "reason": str(data.get("reason", "")), "warnings": warnings_list}


# 10. TRAIN


# Metrics: accuracy and F1, or MAE, RMSE and R2
def _score(problem_type, y_true, y_pred):
    if problem_type == "Classification":
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        return float(f1), {
            "accuracy": _num(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": _num(balanced_accuracy_score(y_true, y_pred)),
            "f1_macro": _num(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted": _num(f1),
        }

    r2 = r2_score(y_true, y_pred)
    return float(r2), {
        "mae": _num(mean_absolute_error(y_true, y_pred)),
        "rmse": _num(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": _num(r2),
    }


# Pipeline: preprocessing, optional SMOTE and feature selection, then model
def _make_pipeline(preprocessor, model, plan, problem_type, y):
    """preprocessor -> (SMOTE) -> (feature selection) -> model.
    imblearn Pipeline ONLY when SMOTE is really used (Classification)."""
    prep = clone(preprocessor)
    use_smote, smote_step = False, None

    if plan.get("use_smote") and problem_type == "Classification" and HAS_IMBLEARN:
        smallest = int(y.value_counts().min())
        if smallest >= 3:
            k = max(1, min(5, int(smallest * 0.75) - 1))
            smote_step = ("smote", SMOTE(k_neighbors=k, random_state=RANDOM_STATE))
            use_smote = True

    if use_smote:
        # imblearn Pipeline does not allow a nested Pipeline, so flatten the steps
        steps = [(f"prep_{name}", step) for name, step in prep.steps]
        steps.append(smote_step)
    else:
        steps = [("preprocessor", prep)]

    if plan.get("feature_selection"):
        rf_cls = (RandomForestClassifier if problem_type == "Classification"
                  else RandomForestRegressor)
        steps.append(("selector", SelectFromModel(
            rf_cls(n_estimators=100, random_state=RANDOM_STATE), threshold="median")))

    steps.append(("model", model))
    return ImbPipeline(steps) if use_smote else SkPipeline(steps)


# Trains the pipeline, with class weights if requested
def _fit(pipe, X, y, balance):
    """Fit; uses class-balanced sample weights when asked."""
    if balance:
        w = compute_sample_weight("balanced", y)
        try:
            pipe.fit(X, y, model__sample_weight=w)
            return pipe
        except (TypeError, ValueError) as error:
            if "sample_weight" not in str(error):
                raise
    pipe.fit(X, y)
    return pipe


# 5-fold cross-validation splitter
def _make_cv(problem_type, y, n_splits=5):
    if problem_type == "Classification" and y.value_counts().min() >= n_splits:
        return StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)
    return KFold(n_splits, shuffle=True, random_state=RANDOM_STATE)


# Average cross-validation score of one model
def _cv_score(preprocessor, model_factory, problem_type, X, y, balance, plan):
    """Average CV score. `model_factory()` returns a fresh model each fold."""
    scores, all_metrics = [], []
    for tr, va in _make_cv(problem_type, y).split(X, y):
        pipe = _make_pipeline(preprocessor, model_factory(), plan, problem_type, y)
        _fit(pipe, X.iloc[tr], y.iloc[tr], balance)
        s, m = _score(problem_type, y.iloc[va], pipe.predict(X.iloc[va]))
        scores.append(s)
        all_metrics.append(m)
    avg = {k: _num(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
    return float(np.mean(scores)), avg


# train_models(): compare, optionally ensemble and tune, test and save the best model
def train_models(file_path, target, problem_type, plan, model_specs, artifact_path,
                 include_defaults=True):
    """
    1. split the (safe-cleaned) data
    2. compare the LLM-chosen models + default models with 5-fold CV on the train part
       (each fold gets its own freshly fitted preprocessing -> no leakage)
    3. optional: stacking ensemble, hyper-parameter tuning, SMOTE, weights,
       feature selection (all switched on through `plan`)
    4. refit the winner on the full train part, score on the untouched test set
    `artifact_path` should be unique per chat, e.g. artifacts/<thread_id>.joblib
    """
    # Step 1: split the data
    X_train, X_test, y_train, y_test, split_info = split_data(file_path, target, problem_type)

    label_encoder = None
    if problem_type == "Classification":
        label_encoder = LabelEncoder().fit(pd.concat([y_train, y_test]).astype(str))
        y_train = pd.Series(label_encoder.transform(y_train.astype(str)), index=y_train.index)
        y_test = pd.Series(label_encoder.transform(y_test.astype(str)), index=y_test.index)

    is_clf = problem_type == "Classification"
    use_smote = bool(plan.get("use_smote")) and is_clf and HAS_IMBLEARN
    # SMOTE changes the row count, so sample weights cannot be combined with it
    balance = bool(plan.get("balance_classes")) and is_clf and not use_smote
    tune = bool(plan.get("tune_hyperparameters"))

    # LLM-chosen models + default models for this problem type
    if include_defaults:
        model_specs = merge_default_specs(model_specs, problem_type)

    preprocessor = build_preprocessor(X_train, plan)

    # ---- compare models
    results, failed = [], []
    # Step 2: score every model with cross-validation
    for spec in model_specs:
        try:
            score, metrics = _cv_score(
                preprocessor,
                lambda s=spec: build_any_model(s, problem_type),
                problem_type, X_train, y_train, balance, plan)
            
            results.append({
                "model": spec["name"],
                "spec": spec,
                "validation_score": round(score, 4),
                "validation_score_raw": float(score),
                "metrics": metrics
            })

        except Exception as error:
            failed.append({"model": spec.get("name"), "error": str(error)})

    if not results:
        raise ValueError(f"All models failed: {failed}")

    best_single = max(results, key=lambda r: r["validation_score_raw"])

    # ---- optional stacking ensemble of the top 3
    # Step 3: optional stacking ensemble of the top 3
    stack_factory = None
    if plan.get("ensemble") and len(results) >= 2:
        try:
            top = sorted(results, key=lambda r: r["validation_score"], reverse=True)[:3]
            Stack = StackingClassifier if is_clf else StackingRegressor

            def stack_factory(top=top):
                return Stack(
                    estimators=[(r["model"], build_any_model(r["spec"], problem_type))
                                for r in top],
                    cv=3)

            score, metrics = _cv_score(preprocessor, stack_factory, problem_type,
                                       X_train, y_train, balance, plan)
            stack_of = [r["model"] for r in top]
            results.append({
                "model": "StackingEnsemble",
                "spec": {"name": "StackingEnsemble", "stack_of": stack_of},
                "validation_score": round(score, 4), "validation_score_raw": float(score), "metrics": metrics})
        except Exception as error:
            stack_factory = None
            failed.append({"model": "StackingEnsemble", "error": str(error)})

    best = max(results, key=lambda r: r["validation_score_raw"])
    ensemble_wins = best["model"] == "StackingEnsemble" and stack_factory is not None
    best_name = best["model"]
    # best_spec is always a real single model, so "Generate Python Code" keeps working
    best_spec = best_single["spec"]

    # ---- optional hyper-parameter tuning (single model only)
    # Step 4: optional tuning with RandomizedSearchCV
    if tune and not ensemble_wins:

        base_model = build_any_model(best_spec, problem_type)
        valid = base_model.get_params()

        space = {
            f"model__{k}": v
            for k, v in DEFAULT_SEARCH_SPACES.get(
                type(base_model).__name__, {}
            ).items()
            if k in valid
        }

        if space:

            pipe = _make_pipeline(
                preprocessor,
                base_model,
                plan,
                problem_type,
                y_train
            )

            search = RandomizedSearchCV(
                pipe,
                space,
                n_iter=min(
                    15,
                    int(np.prod([len(v) for v in space.values()]))
                ),
                cv=_make_cv(problem_type, y_train),
                scoring="f1_weighted" if is_clf else "r2",
                random_state=RANDOM_STATE,
                n_jobs=1,
            )

            fit_params = {}

            if balance:
                fit_params["model__sample_weight"] = (
                    compute_sample_weight("balanced", y_train)
                )

            try:
                search.fit(X_train, y_train, **fit_params)

                # keep the tuned settings only if the CV score is not worse
                if _num(search.best_score_) >= _num(best_single["validation_score_raw"]):
                    tuned = {
                        k.replace("model__", ""): _py(v)
                        for k, v in search.best_params_.items()
                    }
                    best_spec = {
                        **best_spec,
                        "params": {**(best_spec.get("params") or {}), **tuned},
                    }

            except Exception as error:
                print(f"Tuning failed, original settings kept: {error}")

    # ---- final fit on the full train part, score on the untouched test set

    # Step 5: train the winner and evaluate on test data
    final_model = (
        stack_factory()
        if ensemble_wins
        else build_any_model(best_spec, problem_type)
    )

    final_pipeline = _make_pipeline(
        preprocessor,
        final_model,
        plan,
        problem_type,
        y_train
    )

    _fit(final_pipeline, X_train, y_train, balance)

    _, evaluation_metrics = _score(
        problem_type,
        y_test,
        final_pipeline.predict(X_test)
    )

    baseline = (
        _num(y_test.value_counts(normalize=True).max())
        if is_clf
        else None
    )

    # ---- save trained model artifact

    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)

    # Step 6: save the trained pipeline with joblib.dump()
    joblib.dump(
        {
            "pipeline": final_pipeline,
            "model_name": best_name,
            "model_spec": best_spec,
            "problem_type": problem_type,
            "target_column": target,
            "feature_columns": X_train.columns.tolist(),
            "evaluation_metrics": evaluation_metrics,
            "fe_plan": plan,
            "label_encoder": label_encoder,
        },
        artifact_path,
    )
    
    return {
        "problem_type": problem_type,
        "best_model_name": best_name,
        "best_model_spec": best_spec,
        "model_results": results,
        "failed_models": failed,
        "evaluation_metrics": evaluation_metrics,
        "baseline": baseline,
        "artifact_path": artifact_path,
        "split_info": split_info,
    }


# 11. PREDICT

# predict_from_input(): loads the saved model and predicts one row
def predict_from_input(input_data, artifact_path):
    artifact = joblib.load(artifact_path)

    pipeline = artifact["pipeline"]
    feature_columns = artifact["feature_columns"]
    target_column = artifact["target_column"]

    if not isinstance(input_data, dict):
        raise TypeError("Input data must be a dictionary.")

    if target_column in input_data:
        raise ValueError(f"Do not provide the target column '{target_column}' as input.")

    missing_columns = [c for c in feature_columns if c not in input_data]
    extra_columns = [c for c in input_data if c not in feature_columns]

    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")
    if extra_columns:
        raise ValueError(f"Unexpected feature columns: {extra_columns}")

    input_df = pd.DataFrame([input_data], columns=feature_columns)
    prediction = pipeline.predict(input_df)[0]

    # classification: numeric label -> original class name
    label_encoder = artifact.get("label_encoder")
    if label_encoder is not None:
        prediction = label_encoder.inverse_transform([int(prediction)])[0]

    return {
        "target_column": target_column,
        "problem_type": artifact["problem_type"],
        "prediction": prediction.item() if hasattr(prediction, "item") else prediction,
    }


# 12. CODE GENERATION

REQUIRED_IN_CODE = ("joblib.dump", "def predict", "__main__", "train_test_split", "cross_val")


def extract_code(response):
    """Pull Python code out of an LLM reply, even if wrapped in ``` fences."""
    text = str(response).strip()

    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    else:  # opening fence without a closing one
        text = re.sub(r"^```(?:python|py)?[ \t]*\n", "", text, flags=re.IGNORECASE)

    return text.strip() + "\n"


def save_generated_code(code, output_path):
    """Check the script is valid Python and has the key parts, then save it."""
    try:
        compile(code, output_path, "exec")
    except SyntaxError as error:
        raise ValueError(f"Generated code has a syntax error: {error}")

    missing = [part for part in REQUIRED_IN_CODE if part not in code]
    if missing:
        raise ValueError(f"Generated code is missing required parts: {missing}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(code)

    return output_path


def model_source(spec, problem_type):
    """Return (import line, constructor code) for the winning model."""
    model = build_any_model(spec, problem_type)
    cls = type(model)
    module_name = cls.__module__.split("._")[0]
    params = {k: v for k, v in model.get_params(deep=False).items()
              if not (isinstance(v, float) and v != v)}  # skip NaN
    return f"from {module_name} import {cls.__name__}", f"{cls.__name__}(**{params!r})"


def ask_code_generation(file_name, target, problem_type, plan, best_model_spec,
                        feature_columns, sample_row, previous_error=""):
    """
    LLM writes ONE self-contained .py script that repeats what the chatbot did:
    load -> clean -> preprocess -> train the best model -> save pickle -> predict.
    The LLM gets the real facts (plan, model, columns) and the chatbot's own
    preprocessing classes as reference, so it copies them instead of guessing.
    Returns the code as text. Use save_generated_code() to check and save it.
    (A stacking ensemble is not exported: the best single model is written.)
    """
    model_import, model_code = model_source(best_model_spec, problem_type)

    reference = "\n\n".join(
        inspect.getsource(obj) for obj in (DataFrameCleaner, _build_cleaner, build_preprocessor)
    )

    retry_note = ""
    if previous_error:
        retry_note = f"\nYour previous attempt was rejected. Fix this problem:\n{previous_error}\n"

    prompt = f"""
    You are a senior Python engineer. An AutoML chatbot analysed a dataset and
    trained a model. Write ONE complete, runnable Python script (a single .py file)
    that repeats exactly that work, so a person can run it without the chatbot.
    {retry_note}
    FACTS (use them exactly, do not invent anything):
    - Dataset file name: {file_name}
    - Target column: {target}
    - Problem type: {problem_type}
    - Best model import line: {model_import}
    - Best model (use exactly this constructor): {model_code}
    - Feature columns used by the model: {pprint.pformat(feature_columns)}
    - Feature engineering plan (as a Python dict):
    {pprint.pformat(plan, sort_dicts=False)}
    - Sample input row for the demo prediction:
    {pprint.pformat(sample_row, sort_dicts=False)}

    REFERENCE CODE from the chatbot. Copy DataFrameCleaner, _build_cleaner and
    build_preprocessor into the script UNCHANGED (keep the names). They need the
    imports they use and the constant RARE_CATEGORY_FREQ = 0.01.
    They also need: from sklearn.pipeline import Pipeline as SkPipeline

    {reference}

    SCRIPT REQUIREMENTS
    1. Imports only: os, sys, warnings, numpy, pandas, joblib, scikit-learn, the
    single model import line given above (it may come from xgboost, lightgbm or
    catboost), and imbalanced-learn ONLY if FE_PLAN["use_smote"] is true.
    No langchain, groq, dotenv, internet access or API keys.
    2. Constants at the top: DATA_PATH (the first command-line argument if given,
    otherwise the dataset file name above), TARGET, MODEL_PATH = "model.pkl",
    RANDOM_STATE = 42, RARE_CATEGORY_FREQ = 0.01, FE_PLAN (the dict above, with
    Python True/False/None), FEATURE_COLUMNS, SAMPLE_INPUT.
    3. load_data(): read CSV or Excel by file extension; drop rows with a missing
    target; if FE_PLAN["drop_duplicates"] is true drop duplicate rows; drop the
    columns listed in FE_PLAN["drop_columns"] (each item is a dict with a
    "column" key); for Regression convert the target to numbers and drop rows
    where that fails; drop feature columns that are completely empty.
    4. Split with train_test_split(test_size=0.2, random_state=RANDOM_STATE).
    For Classification use stratify=y only when every class has at least 2 rows
    and there are at least 10 rows.
    5. For Classification only: fit a sklearn LabelEncoder on the target converted
    to strings (y.astype(str)), and use the encoded integer labels for training
    and evaluation. For Regression there is no label encoder (use None).
    6. Build Pipeline([("preprocessor", build_preprocessor(X_train, FE_PLAN)),
    ("model", <the model constructor above>)]) and fit it on the TRAIN part only.
    6b. If FE_PLAN["use_smote"] is true and the problem is Classification, use
        imblearn.pipeline.Pipeline and insert ("smote", SMOTE(k_neighbors=<min(5,
        smallest train class count - 1), at least 1>, random_state=RANDOM_STATE))
        between the preprocessor and the model. Else if FE_PLAN["balance_classes"]
        is true and the problem is Classification, compute
        w = compute_sample_weight("balanced", y_train)
        (from sklearn.utils.class_weight import compute_sample_weight)
        and fit with pipeline.fit(X_train, y_train, model__sample_weight=w).
        Otherwise fit normally.
    6c. If FE_PLAN["feature_selection"] is true, add
        ("selector", SelectFromModel(RandomForest(Classifier or Regressor)(n_estimators=100,
        random_state=RANDOM_STATE), threshold="median")) before the model.
    6d. Before the final fit (STEP 4 of the output), compare the model with simple
    baselines using 5-fold cross-validation on the TRAIN part only: for
    Classification DummyClassifier(strategy="most_frequent") and
    LogisticRegression(max_iter=1000) scored with "f1_weighted"; for Regression
    DummyRegressor() and Ridge() scored with "r2". Use cross_val_score with the same
    preprocessor, print mean +/- std for each model and for the final model.
    7. Evaluate on the test part and print the metrics: accuracy, balanced accuracy,
    macro F1 and weighted F1 plus classification_report and the confusion matrix
    (as a labelled DataFrame) for Classification (zero_division=0); MAE, RMSE, R2
    and the largest over- and under-prediction for Regression.
    7b. Print the top 10 feature importances if the model has feature_importances_
    or coef_ (otherwise print one line saying it is not available).
    8. Save with joblib.dump a dict with the keys "pipeline", "feature_columns",
    "target_column", "problem_type" and "label_encoder" to MODEL_PATH. Add a
    short comment that this file is the saved (pickled) model and can be shared
    and loaded later.
    9. predict(input_data, model_path=MODEL_PATH): load the saved file, check that
    input_data is a dict with exactly the required feature columns (clear error
    messages otherwise), build a one-row DataFrame in the right column order,
    predict, and for Classification convert the numeric label back to the
    original class name with label_encoder.inverse_transform. Return the
    prediction as a plain Python value (use .item() on numpy values).
    10. Add a show_overview(df) function (STEP 2) that prints the shape, column
    types, missing values per column and the target distribution (class counts
    for Classification, describe() for Regression).
    11. Structure: small functions, one per step, and a log_step(number, title)
    helper that prints a heading. The main block runs these printed steps in order:
    1 load and clean, 2 dataset overview, 3 split, 4 baseline comparison,
    5 train final model, 6 evaluate, 7 save, 8 sample prediction. Then print "Done."
    12. Beginner friendly: a module docstring explaining how to run the script,
    section comments and docstrings.
    13. The script must be COMPLETE: never use "...", "pass" placeholders or
    "rest of the code"; write every function in full. It must run with
    python script.py and exit with code 0.

    Return ONLY the Python code inside a single ```python code block.
    No explanation before or after it.
    """
    return extract_code(llm_text(prompt))


def generate_pipeline_code(file_name, target, problem_type, plan, best_model_spec,
                           feature_columns, sample_row, output_path, retries=1):
    """Ask the LLM for the script, check it, save it. Retries once on a bad script."""
    error = ""
    for _ in range(retries + 1):
        code = ask_code_generation(
            file_name, target, problem_type, plan, best_model_spec,
            feature_columns, sample_row, previous_error=error,
        )
        try:
            save_generated_code(code, output_path)
            return {"code": code, "code_path": output_path}
        except ValueError as problem:
            error = str(problem)

    raise ValueError(error)
