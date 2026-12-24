"""Use SHAP to show which clues push the model towards predicting failure."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("data/falcon9_launches.csv", parse_dates=["date"])
df = df[
    (df["landing_attempt"] == True)
    & df["landing_success"].notna()
    & df["landing_type"].isin(["ASDS", "RTLS"])
].copy()

y = (~df["landing_success"].astype(bool)).astype(int)  # failure = 1
df["year"] = df["date"].dt.year
df["reused"] = df["reused"].map({True: 1, False: 0})

numbers = ["year", "booster_flight_number", "reused"]
words = ["orbit", "landing_type", "pad"]
X = df[numbers + words].copy()
X[words] = X[words].fillna("Unknown")

prepare = ColumnTransformer(
    [
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("words", OneHotEncoder(handle_unknown="ignore"), words),
    ],
    sparse_threshold=0,
    verbose_feature_names_out=False,
)
ready = pd.DataFrame(prepare.fit_transform(X), columns=prepare.get_feature_names_out())

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(ready, y)

explainer = shap.LinearExplainer(model, ready)
values = explainer.shap_values(ready)

importance = pd.Series(abs(values).mean(axis=0), index=ready.columns)
print("Most influential clues:")
print(importance.sort_values(ascending=False).head(8).round(3))

Path("charts").mkdir(exist_ok=True)
shap.summary_plot(values, ready, max_display=8, show=False)
plt.tight_layout()
plt.savefig("charts/shap_summary.png", dpi=150)
print("\nChart saved to charts/shap_summary.png")
