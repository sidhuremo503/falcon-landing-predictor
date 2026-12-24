"""Streamlit app: estimate the chance that a Falcon 9 booster lands."""

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMBERS = ["year", "booster_flight_number", "reused"]
WORDS = ["orbit", "landing_type", "pad"]


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/falcon9_launches.csv", parse_dates=["date"])
    df = df[
        (df["landing_attempt"] == True)
        & df["landing_success"].notna()
        & df["landing_type"].isin(["ASDS", "RTLS"])
    ].copy()
    df["success"] = df["landing_success"].astype(bool).astype(int)
    df["year"] = df["date"].dt.year
    df["reused"] = df["reused"].map({True: 1, False: 0})
    df[WORDS] = df[WORDS].fillna("Unknown")
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        ("words", OneHotEncoder(handle_unknown="ignore"), WORDS),
    ])
    # No class weighting here, so the percentages are not inflated towards failure
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    return model.fit(df[NUMBERS + WORDS], df["success"])


df = load_data()
model = train_model(df)

st.title("Falcon 9 Landing Predictor")

year = st.slider("Year", int(df["year"].min()), int(df["year"].max()), int(df["year"].max()))
flight = st.slider("Booster flight number (1 = new)", 1, int(df["booster_flight_number"].max()), 5)
orbit = st.selectbox("Orbit", df["orbit"].value_counts().index)
landing_type = st.selectbox("Landing type (ASDS = drone ship, RTLS = on land)", df["landing_type"].value_counts().index)
pad = st.selectbox("Launch pad", df["pad"].value_counts().index)

choice = pd.DataFrame([{
    "year": year,
    "booster_flight_number": flight,
    "reused": int(flight > 1),
    "orbit": orbit,
    "landing_type": landing_type,
    "pad": pad,
}])
chance = model.predict_proba(choice)[0, 1]

st.metric("Estimated chance of a successful landing", f"{chance:.1%}")
st.caption(
    f"Learned from {len(df)} landings with only {int((df['success'] == 0).sum())} failures. "
    "Treat the number as a rough estimate."
)

