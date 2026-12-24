"""First look at the Falcon 9 data."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/falcon9_launches.csv", parse_dates=["date"])
print(f"All launches: {len(df)}")

# Keep only launches where a landing was tried and the result is known
landings = df[(df["landing_attempt"] == True) & df["landing_success"].notna()].copy()
landings["target"] = landings["landing_success"].astype(bool).astype(int)
landings["year"] = landings["date"].dt.year

print(f"Landing attempts: {len(landings)}")
print(f"Successes: {landings['target'].sum()}")
print(f"Failures: {(landings['target'] == 0).sum()}")
print(f"Success rate: {landings['target'].mean():.1%}")

for column in ["year", "landing_type", "orbit", "reused"]:
    print(f"\nBy {column}:")
    print(landings.groupby(column)["target"].agg(["count", "mean"]).round(3))

Path("charts").mkdir(exist_ok=True)
landings.groupby("year")["target"].mean().plot(kind="bar")
plt.title("Falcon 9 landing success rate by year")
plt.ylabel("Success rate")
plt.tight_layout()
plt.savefig("charts/success_by_year.png")
print("\nChart saved to charts/success_by_year.png")