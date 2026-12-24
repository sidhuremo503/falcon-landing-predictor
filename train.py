"""Train and compare models for Falcon 9 landing success."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

df = pd.read_csv("data/falcon9_launches.csv", parse_dates=["date"])

# Landing attempts with a known result, on a drone ship (ASDS) or on land (RTLS)
df = df[
    (df["landing_attempt"] == True)
    & df["landing_success"].notna()
    & df["landing_type"].isin(["ASDS", "RTLS"])
].copy()

# The thing we want to catch is a FAILURE, so failure = 1
y = (~df["landing_success"].astype(bool)).astype(int)

df["year"] = df["date"].dt.year
df["reused"] = df["reused"].map({True: 1, False: 0})

numbers = ["year", "booster_flight_number", "reused"]
words = ["orbit", "landing_type", "pad"]
X = df[numbers + words].copy()
X[words] = X[words].fillna("Unknown")

prepare = ColumnTransformer([
    ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
    ("words", OneHotEncoder(handle_unknown="ignore"), words)
])

CLASS_WEIGHT = 5.5  # Ratio of successes to failures

models = {
    "Always says success": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(class_weight="balanced", max_iter=1000),
    "Random forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42
    ),
    "SVM": SVC(class_weight="balanced"),
    "XGBoost": XGBClassifier(
        n_estimators=100, max_depth=3, scale_pos_weight=CLASS_WEIGHT, random_state=42, n_jobs=-1
    ),
}

print(f"Landings: {len(y)}, failures: {y.sum()}")

# 5-fold time-aware cross-validation (sorted by date)
df_sorted = df.sort_values("date")
tss = TimeSeriesSplit(n_splits=5)

for name, model in models.items():
    # Use the sorted data for time-aware CV
    predicted = cross_val_predict(
        make_pipeline(prepare, model),
        X.loc[df_sorted.index],
        y.loc[df_sorted.index],
        cv=tss
    )
    tn, fp, fn, tp = confusion_matrix(y.loc[df_sorted.index], predicted, labels=[0, 1]).ravel()
    print(f"\n{name}")
    print(f"  Failures caught: {tp} of {tp + fn} (recall {recall_score(y.loc[df_sorted.index], predicted):.0%})")
    print(f"  False alarms: {fp}")
    print(f"  Precision: {precision_score(y.loc[df_sorted.index], predicted, zero_division=0):.0%}")
    
