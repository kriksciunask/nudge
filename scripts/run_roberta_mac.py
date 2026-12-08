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
            "TRAIN_HOURS = 9.0": f"TRAIN_HOURS = {hours}", "BATCH = 64 ": "BATCH = 16 ",
            # Mac GPU shares the 16 GB with everything else: batch 32 of the longest visits ran out of memory (7 Dec)
            "MAX_LEN = 320 ": "MAX_LEN = 256 ",
            "running += loss.item() * len(y); rows += len(y); step += 1":
                "running += loss.item() * len(y); rows += len(y); step += 1\n"
                "        if step % 50 == 0: torch.mps.empty_cache()",
            # second try ran out of memory right after the first validation check (7 Dec 21:50): smaller scoring
            # batches, free the text table, half-size copy of the best weights, clear the GPU cache after checks
            'check_loader = make_loader("valid", 256, rows=check_rows)': 'check_loader = make_loader("valid", 64, rows=check_rows)',
            'loader = make_loader(split, 256)': 'loader = make_loader(split, 64)',
            'print(tokenizer.convert_ids_to_tokens(tensors["train"][0][0][:20].long()))':
                'print(tokenizer.convert_ids_to_tokens(tensors["train"][0][0][:20].long()))\ndel data, part; import gc; gc.collect()',
            'val_loss, val_pr, val_auc = evaluate(check_loader)': 'val_loss, val_pr, val_auc = evaluate(check_loader); torch.mps.empty_cache()',
            'best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}':
                'best_state = {k: v.detach().to("cpu", dtype=torch.float16 if v.is_floating_point() else v.dtype, copy=True) for k, v in model.state_dict().items()}; torch.mps.empty_cache()',
            "model.load_state_dict(best_state)": "model.load_state_dict(best_state); del best_state; gc.collect(); torch.mps.empty_cache()",
            # third try ran out of memory mid-training (7 Dec 23:45): every batch length 1..256 is a new shape for the
            # Mac GPU's caches; rounding up to a multiple of 32 leaves only 8 shapes
            "ids = ids[:, :int(lengths.max())]": "ids = ids[:, :min(MAX_LEN, -(-int(lengths.max()) // 32) * 32)]",
            "CHECK_EVERY = 2000": "CHECK_EVERY = 1000", "VAL_CHECK_N = 20_000": "VAL_CHECK_N = 5_000",
            "plt.show()": "plt.close()"}
if smoke:
    settings["SMOKE = False"] = "SMOKE = True"
for a, b in settings.items():
    assert a in src, a
    src = src.replace(a, b)
exec(compile(src, "08_roberta_finetune", "exec"), {"__name__": "__main__"})
