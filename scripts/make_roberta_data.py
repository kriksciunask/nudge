"""Build the small table the Kaggle RoBERTa notebook reads (notebooks/08_roberta_finetune.ipynb).

Input : data/raw/visits_25pct.parquet (the round-2 visits; same split column as every other model)
Output: kaggle/roberta_data/visits_text.parquet  -> uploaded as a PRIVATE Kaggle dataset
        columns: row (position inside its split, to line scores up again), split, label, text

Train: ALL 2.3 M training visits, shuffled once (seed 42); the notebook reads them in that order for as long as
Kaggle's time limit allows, so whatever it reaches is a random sample. Valid and test: ALL visits, in the same order as notebooks/05_evaluation.ipynb,
so RoBERTa is scored on exactly the same shoppers as the other models.

Run: python scripts/make_roberta_data.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nudge.verbalize import visit_text  # noqa: E402

SEED = 42
OUT = ROOT / "kaggle" / "roberta_data"

visits = pd.read_parquet(ROOT / "data" / "raw" / "visits_25pct.parquet", columns=["tokens", "label", "split"])
parts = []
for split in ("train", "valid", "test"):
    part = visits[visits["split"] == split].reset_index(drop=True)
    part["row"] = np.arange(len(part))
    if split == "train":
        part = part.iloc[np.random.default_rng(SEED).permutation(len(part))]
    parts.append(part)
out = pd.concat(parts, ignore_index=True)
out["text"] = out["tokens"].map(lambda w: visit_text(list(w)))
out = out[["row", "split", "label", "text"]]

OUT.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUT / "visits_text.parquet", index=False)
words = out["text"].str.split().str.len()
print(out.groupby("split")["label"].agg(["count", "mean"]).round(4))
print("words per text: p50", int(words.median()), "| p99", int(words.quantile(0.99)), "| max", int(words.max()))
print("example:", out["text"].iloc[0])
print("saved", OUT / "visits_text.parquet", f"{(OUT / 'visits_text.parquet').stat().st_size / 1e6:.0f} MB")
