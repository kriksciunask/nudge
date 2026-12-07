"""Backup lane: run notebooks/08_roberta_finetune.ipynb on the Mac's GPU (MPS) when Kaggle's GPU queue is stuck.

Same code as on Kaggle, with ON_MAC = True and fewer training visits (TRAIN_LIMIT; the first N of the shuffled
training visits = a random sample). Scores ALL validation and test visits, so scripts/evaluate_roberta.py can compare.

Run: python scripts/run_roberta_mac.py OUT_FOLDER [train_limit] [train_hours] [smoke]
"""

import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
out = pathlib.Path(sys.argv[1]).resolve()
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
hours = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
smoke = len(sys.argv) > 4 and sys.argv[4] == "smoke"
out.mkdir(parents=True, exist_ok=True)
os.environ["VISITS_TEXT"] = str(ROOT / "kaggle" / "roberta_data" / "visits_text.parquet")
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.chdir(out)

nb = json.loads((ROOT / "notebooks" / "08_roberta_finetune.ipynb").read_text())
src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
settings = {"ON_MAC = False": "ON_MAC = True", "TRAIN_LIMIT = None": f"TRAIN_LIMIT = {limit}",
            "TRAIN_HOURS = 9.0": f"TRAIN_HOURS = {hours}", "BATCH = 64 ": "BATCH = 32 ",
            "CHECK_EVERY = 2000": "CHECK_EVERY = 500", "VAL_CHECK_N = 20_000": "VAL_CHECK_N = 5_000",
            "plt.show()": "plt.close()"}
if smoke:
    settings["SMOKE = False"] = "SMOKE = True"
for a, b in settings.items():
    assert a in src, a
    src = src.replace(a, b)
exec(compile(src, "08_roberta_finetune", "exec"), {"__name__": "__main__"})
