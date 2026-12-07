"""Score the fine-tuned RoBERTa-large next to our models, exactly as notebooks/05_evaluation.ipynb does.

Input : data/raw/visits_25pct.parquet, results/evaluation_final.json + results/tuned/*.npy (our models, seed-averaged),
        results/roberta/roberta_val.npy, roberta_test.npy, history.json (downloaded from the Kaggle notebook 08)
Output: results/roberta_quality.csv, results/roberta_differences.csv, results/roberta_money.csv, results/roberta_top10.csv

Same test shoppers, same cut-off rule (best F1 on VALIDATION), same money rule (discount the 80% / 60% of cart
abandoners with the lowest score, cut-off from validation), same bootstrap over shoppers (200 draws).
RoBERTa is ONE seed (one run fits the free GPU budget), so it is also compared with our Transformer's seed 42 alone.

Run: python scripts/evaluate_roberta.py [folder]
     folder = one run (roberta_val.npy, roberta_test.npy) or a folder of runs (s42/, s43/, ...; scores averaged
     over seeds, like our models). Output files are named after the folder, e.g. results/roberta_quality.csv.
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nudge.evaluate import bootstrap, money, pick_cutoff, quality, top_share_rate  # noqa: E402

SEED, BOOT_N = 42, 200
ROBERTA = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "roberta"
TUNED, OUT = ROOT / "results" / "tuned", ROOT / "results"

visits = pd.read_parquet(ROOT / "data" / "raw" / "visits_25pct.parquet",
                         columns=["user_id", "label", "decide_time", "cart_value", "next_order_value", "split"])
val_df = visits[visits["split"] == "valid"].reset_index(drop=True)
test_df = visits[visits["split"] == "test"].reset_index(drop=True)
y_val, y_test = val_df["label"].to_numpy(), test_df["label"].to_numpy()

final = json.loads((OUT / "evaluation_final.json").read_text())
scores = {}
for name, info in final.items():
    scores[name] = {part: np.mean([np.load(TUNED / f"{tag}_{part}.npy") for tag in info["tags"]], axis=0) for part in ("val", "test")}
seed42 = final["Transformer"]["tags"][0]
assert seed42.endswith("_s42")
scores["Transformer (seed 42 only)"] = {part: np.load(TUNED / f"{seed42}_{part}.npy") for part in ("val", "test")}
runs = [ROBERTA] if (ROBERTA / "roberta_test.npy").exists() else sorted(d for d in ROBERTA.iterdir() if (d / "roberta_test.npy").exists())
assert runs, f"no roberta_test.npy in {ROBERTA}"
R = f"RoBERTa-large (fine-tuned, {len(runs)} seed{'s' if len(runs) > 1 else ''})"
scores[R] = {part: np.mean([np.load(d / f"roberta_{part}.npy") for d in runs], axis=0) for part in ("val", "test")}
if len(runs) > 1:
    first = runs[0]
    scores["RoBERTa-large (seed 42 only)"] = {part: np.load(first / f"roberta_{part}.npy") for part in ("val", "test")}
print("RoBERTa runs:", [str(d) for d in runs])
for name, s in scores.items():
    assert len(s["val"]) == len(val_df) and len(s["test"]) == len(test_df), f"{name}: rows do not match"

cutoffs = {name: pick_cutoff(y_val, s["val"]) for name, s in scores.items()}
frame = test_df.copy()
for name, s in scores.items():
    frame[name] = s["test"]

METRICS = ("auc", "pr_auc", "precision", "recall", "f1")
PAIRS = [(R, "Transformer"), (R, "Logistic regression")]
PAIRS.append(("RoBERTa-large (seed 42 only)" if len(runs) > 1 else R, "Transformer (seed 42 only)"))


def ladder(d):
    yy, out = d["label"].to_numpy(), {}
    for name in scores:
        q = quality(yy, d[name].to_numpy(), cutoffs[name])
        out.update({(name, k): q[k] for k in METRICS})
    for a, b in PAIRS:   # paired: both models on the SAME resampled shoppers
        for k in ("auc", "pr_auc"):
            out[(f"{a} − {b}", k)] = out[(a, k)] - out[(b, k)]
    return out


point = ladder(frame)
ranges = bootstrap(frame, ladder, n=BOOT_N, seed=SEED)
quality_table = pd.DataFrame({k: {n: point[(n, k)] for n in scores} for k in METRICS})
quality_table.insert(0, "cut-off", pd.Series(cutoffs))
for k in ("auc", "pr_auc", "f1"):
    quality_table[f"{k} 95%"] = [f"{ranges[(n, k)][0]:.3f}–{ranges[(n, k)][1]:.3f}" for n in scores]
diff_table = pd.DataFrame([{"comparison": f"{a} − {b}", "metric": k.upper().replace("_", "-"),
                            "difference": point[(f"{a} − {b}", k)],
                            "95% range": f"{ranges[(f'{a} − {b}', k)][0]:+.4f} to {ranges[(f'{a} − {b}', k)][1]:+.4f}",
                            "clearly different?": "yes" if np.sign(ranges[(f"{a} − {b}", k)][0]) == np.sign(ranges[(f"{a} − {b}", k)][1]) else "no"}
                           for a, b in PAIRS for k in ("auc", "pr_auc")]).set_index(["comparison", "metric"])

val_cart = val_df["cart_value"].to_numpy() > 0
policies = {"Industry rule (everyone)": np.ones(len(test_df), dtype=bool)}
for share in (0.8, 0.6):
    for name in scores:
        policies[f"{name} ({share:.0%})"] = scores[name]["test"] < np.quantile(scores[name]["val"][val_cart], share)
for p, give in policies.items():
    frame[f"give: {p}"] = give
KEYS = ("discounts_sent", "wasted_eur", "came_back_anyway_with_discount", "left_without_nudge")


def money_numbers(d):
    return {(p, k): v for p in policies for k, v in money(d, d[f"give: {p}"].to_numpy()).items() if k in KEYS}


money_point = money_numbers(frame)
money_ranges = bootstrap(frame, money_numbers, n=BOOT_N, seed=SEED)
money_table = pd.DataFrame([{"policy": p, "discounts": money_point[(p, "discounts_sent")],
                             "€ wasted": round(money_point[(p, "wasted_eur")]),
                             "€ wasted 95%": "{:,.0f}–{:,.0f}".format(*money_ranges[(p, "wasted_eur")]),
                             "came back anyway, with discount": money_point[(p, "came_back_anyway_with_discount")],
                             "left without a nudge": money_point[(p, "left_without_nudge")],
                             "left without 95%": "{:,.0f}–{:,.0f}".format(*money_ranges[(p, "left_without_nudge")])}
                            for p in policies]).set_index("policy")
top_table = pd.DataFrame({"come-back rate in top 10%": {n: top_share_rate(y_test, frame[n].to_numpy(), 0.10) for n in scores}})
top_table["times the average"] = top_table.iloc[:, 0] / y_test.mean()

NAME = ROBERTA.name if ROBERTA.name.startswith("roberta") else "roberta"
quality_table.round(4).to_csv(OUT / f"{NAME}_quality.csv")
diff_table.round(4).to_csv(OUT / f"{NAME}_differences.csv")
money_table.to_csv(OUT / f"{NAME}_money.csv")
top_table.round(4).to_csv(OUT / f"{NAME}_top10.csv")
pd.set_option("display.width", 200)
print(quality_table.round(4), "\n\n", diff_table.round(4), "\n\n", money_table, "\n\n", top_table.round(4))
for history in [d / "history.json" for d in runs if (d / "history.json").exists()]:
    h = json.loads(history.read_text())
    print(f"{history.parent.name}: {h.get('train_visits_seen', '?'):,} of {h.get('train_visits_available', '?'):,} training visits, "
          f"{h.get('train_hours', 0):.1f} h, best step {h.get('best_step')} of {h.get('steps_done')}")
