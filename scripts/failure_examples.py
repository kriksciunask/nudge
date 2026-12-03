"""Five failures as real examples: one test visit per weak spot, for slide 4 and report section 6.

Each example is picked by a fixed rule from the final Transformer's test scores (3-seed average,
results/tuned/transformer_4eb04ce3_s4{2,3,4}_test.npy, AUC 0.729), so anyone with the data gets the same five.
Rules (test visits only; ties broken by the file order):
  1. One click:        1 click, came back            -> lowest score
  2. New shopper:      "new", 3-8 clicks, came back  -> lowest score
  3. Not logged in:    shopper's only scored visit, 1-8 clicks, did not come back -> highest score
  4. Very long visit:  30+ clicks, did not come back -> highest score
  5. Expensive:        "returning", 3-7 clicks, 2+ slow (long) views of expensive products, came back -> lowest score

Input:  data/raw/visits_25pct.parquet, results/tuned/transformer_4eb04ce3_s*_test.npy
Output: results/failure_examples.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

v = pd.read_parquet(ROOT / "data/raw/visits_25pct.parquet")
t = v[v["split"] == "test"].reset_index(drop=True)
t["score"] = np.mean([np.load(ROOT / f"results/tuned/transformer_4eb04ce3_s{s}_test.npy") for s in (42, 43, 44)], axis=0)

first = t["tokens"].str[0]
scored_visits = t.groupby("user_id")["visit"].transform("size")
slow_expensive = t["tokens"].apply(lambda w: sum("expensive" in x and "long" in x for x in w))

rules = [
    ("1. One click", (t["n_clicks"] == 1) & (t["label"] == 1), True),
    ("2. New shopper", (first == "new") & t["n_clicks"].between(3, 8) & (t["label"] == 1), True),
    ("3. Not logged in / other device", (scored_visits == 1) & t["n_clicks"].between(1, 8) & (t["label"] == 0), False),
    ("4. Very long visit", (t["n_clicks"] >= 30) & (t["label"] == 0), False),
    ("5. Expensive product", (first == "returning") & t["n_clicks"].between(3, 7) & (slow_expensive >= 2) & (t["label"] == 1), True),
]

rows = []
for name, mask, lowest in rules:
    r = t[mask].sort_values("score", ascending=lowest, kind="stable").iloc[0]
    rows.append({"failure": name, "score": round(float(r["score"]), 4), "label": int(r["label"]),
                 "n_clicks": int(r["n_clicks"]), "cart_value": round(float(r["cart_value"]), 2),
                 "days_to_buy": None if pd.isna(r["days_to_buy"]) else round(float(r["days_to_buy"]), 2),
                 "next_order_value": None if pd.isna(r["next_order_value"]) else round(float(r["next_order_value"]), 2),
                 "words": " ".join(r["tokens"])})

out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/failure_examples.csv", index=False)
print(out.drop(columns="words").to_string(index=False))
for w in out["words"]:
    print(w[:160])
