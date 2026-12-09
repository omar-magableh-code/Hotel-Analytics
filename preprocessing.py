"""preprocessing.py - DS230 Phase 1, Requirements 8-10.

Everything learned from data (the Children median, imputers, scalers, one-hot
categories and rare-category groups) is fitted inside fit(). Calling fit() on a
training fold and transform() on any other rows never uses the other rows.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Feature definitions (Requirement 4 eligibility matrix)
# ---------------------------------------------------------------------------
FORBIDDEN = {"record_id", "IsCanceled", "ADR", "ReservationStatus", "ReservationStatusDate"}
POST_BOOKING = {"AssignedRoomType", "BookingChanges", "DaysInWaitingList",
                "RequiredCarParkingSpaces", "TotalOfSpecialRequests"}

NUMERIC_BOOKING = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                   "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
                   "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"]
CATEGORICAL_BOOKING = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
                       "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType", "hotel_source"]
POST_NUMERIC = ["BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests"]
POST_CATEGORICAL = ["AssignedRoomType"]

# Requirement 8: engineered features (booking-time only, no target derivatives)
ENGINEERED = ["TotalGuests", "WeekendNightShare", "PrevCancelRate",
              "ArrivalDayOfWeek", "GuestNights", "NoAgentFlag"]

# Requirement 8 / F17: redundancy decisions (see notebook correlation output)
REDUCED_DROP = {"ArrivalDateWeekNumber", "GuestNights"}

TASK_NUMERIC = {
    "classification": NUMERIC_BOOKING,
    "clustering": NUMERIC_BOOKING,
    "regression": NUMERIC_BOOKING + POST_NUMERIC,      # retrospective framing (Req 4)
}
TASK_CATEGORICAL = {
    "classification": CATEGORICAL_BOOKING,
    "clustering": CATEGORICAL_BOOKING,
    "regression": CATEGORICAL_BOOKING + POST_CATEGORICAL,
}


def assert_eligible(task, cols):
    cols = set(cols)
    assert not cols & FORBIDDEN, f"forbidden inputs: {cols & FORBIDDEN}"
    if task != "regression":
        assert not cols & POST_BOOKING, f"post-booking inputs in {task}: {cols & POST_BOOKING}"


def feature_set(task, variant="original+engineered"):
    """Return (numeric_cols, categorical_cols) for a task and a feature variant.

    variant: "original" | "original+engineered" | "reduced"
    """
    if task not in TASK_NUMERIC:
        raise ValueError(f"unknown task: {task}")
    num = list(TASK_NUMERIC[task])
    cat = list(TASK_CATEGORICAL[task])
    if variant == "original":
        pass
    elif variant == "original+engineered":
        num = num + ENGINEERED
    elif variant == "reduced":
        num = [c for c in num if c not in REDUCED_DROP] + [e for e in ENGINEERED if e not in REDUCED_DROP]
    else:
        raise ValueError(f"unknown variant: {variant}")
    assert_eligible(task, num + cat)
    return num, cat


def _safe_ratio(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)
    return out


class BookingFeatures(BaseEstimator, TransformerMixin):
    """Adds the six engineered features (Requirement 8).

    fit() learns one value: the median of Children on the training rows.
    transform() never learns anything, so it is safe on unseen records.
    Raw columns are kept; engineered columns are appended.
    """

    def fit(self, X, y=None):
        self.input_columns_ = list(X.columns)
        self.children_median_ = float(pd.to_numeric(X["Children"], errors="coerce").median())
        return self

    def transform(self, X):
        X = X.copy()
        children = pd.to_numeric(X["Children"], errors="coerce").fillna(self.children_median_).to_numpy(float)
        adults = X["Adults"].to_numpy(float)
        babies = X["Babies"].to_numpy(float)
        sw = X["StaysInWeekendNights"].to_numpy(float)
        swk = X["StaysInWeekNights"].to_numpy(float)
        prev_c = X["PreviousCancellations"].to_numpy(float)
        prev_nc = X["PreviousBookingsNotCanceled"].to_numpy(float)
        nights = sw + swk

        arrival = pd.to_datetime(
            X["ArrivalDateYear"].astype(int).astype(str) + " "
            + X["ArrivalDateMonth"].astype(str) + " "
            + X["ArrivalDateDayOfMonth"].astype(int).astype(str),
            format="%Y %B %d", errors="coerce")

        total_guests = adults + babies + children
        X["TotalGuests"] = total_guests
        X["WeekendNightShare"] = _safe_ratio(sw, nights)
        X["PrevCancelRate"] = _safe_ratio(prev_c, prev_c + prev_nc)
        X["ArrivalDayOfWeek"] = arrival.dt.dayofweek.astype(float).to_numpy()
        X["GuestNights"] = total_guests * nights
        X["NoAgentFlag"] = X["Agent"].isna().astype(int).to_numpy()
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(self.input_columns_ + ENGINEERED)


# ---------------------------------------------------------------------------
# Categorical cleaning (Requirement 5 decision: missing = explicit 'Missing')
# ---------------------------------------------------------------------------
def clean_categories(df):
    out = {}
    for c in df.columns:
        s = df[c]
        if c in ("Agent", "Company"):          # float codes -> clean strings
            out[c] = s.map(lambda v: "Missing" if pd.isna(v) else str(int(v)))
        else:
            out[c] = s.where(s.notna(), "Missing").astype(str)
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------------------
# Preprocessing and pipelines (Requirement 10)
# ---------------------------------------------------------------------------
def make_preprocessor(num_cols, cat_cols=(), impute="median", scaler=None,
                      min_frequency=50, sparse=False):
    """ColumnTransformer with separate numeric and categorical branches.

    Parameter names used by GridSearchCV in Requirement 11:
      prep__num__imputer__strategy, prep__num__scaler, prep__cat__onehot__min_frequency
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy=impute)),
        ("scaler", scaler if scaler is not None else StandardScaler()),
    ])
    transformers = [("num", num_pipe, list(num_cols))]
    if len(cat_cols):
        cat_pipe = Pipeline([
            ("clean", FunctionTransformer(clean_categories, feature_names_out="one-to-one")),
            ("onehot", OneHotEncoder(min_frequency=min_frequency,
                                     handle_unknown="infrequent_if_exist",
                                     sparse_output=sparse)),
        ])
        transformers.append(("cat", cat_pipe, list(cat_cols)))
    return ColumnTransformer(transformers, remainder="drop",
                             sparse_threshold=1.0 if sparse else 0.0)


def build_pipeline(task, variant="original+engineered", **prep_kwargs):
    """Full workflow: engineered features -> preprocessing -> model (none for clustering)."""
    num, cat = feature_set(task, variant)
    steps = [("features", BookingFeatures()),
             ("prep", make_preprocessor(num, cat, **prep_kwargs))]
    if task == "classification":
        steps.append(("model", LogisticRegression(max_iter=2000)))
    elif task == "regression":
        steps.append(("model", Ridge()))
    return Pipeline(steps)


def build_representation(num_cols, cat_cols=(), **prep_kwargs):
    """Unsupervised representation (Requirement 9): features + preprocessing, no model."""
    assert_eligible("clustering", list(num_cols) + list(cat_cols))
    return Pipeline([("features", BookingFeatures()),
                     ("prep", make_preprocessor(num_cols, cat_cols, **prep_kwargs))])
