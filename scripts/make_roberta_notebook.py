"""Writes notebooks/08_roberta_finetune.ipynb (runs on Kaggle, GPU T4 x2) and its kernel-metadata.json.

Run: python scripts/make_roberta_notebook.py
"""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAGGLE_USER = "kriksciunas"
DATASET = f"{KAGGLE_USER}/nudge-roberta-visits"
KERNEL = f"{KAGGLE_USER}/nudge-08-roberta-finetune"

cells = [
("md", """# 08 · Pretrained comparison: fine-tuning RoBERTa-large (355 M parameters)

**Purpose.** The lecturer suggested comparing our small Transformer (29,569 parameters, trained only on our visits) with a
**pretrained** model of several hundred million parameters, fine-tuned on our task. A Hugging Face model may only be a
comparison, never the main model (course rules), so this is a side experiment.

**Model.** `roberta-large` (Liu et al. 2019): a Transformer **encoder**, the same design as ours (self-attention
softmax(QKᵀ/√d)V, position embeddings, a first summary token `<s>` like our `<cls>`-style token), but 24 blocks,
d = 1024, 16 heads, about **355 M parameters**, pretrained on ~160 GB of English text. Fine-tuning = keep the pretrained
weights, put one linear layer + sigmoid on the first token (one logit), and train everything a little on our visits
with a small learning rate and the same loss as our models (binary cross-entropy).

**Input.** Kaggle dataset `nudge-roberta-visits`: each visit written as English (nudge/verbalize.py), e.g.
*"Returning shopper. Viewed expensive product. Added expensive product to cart again quickly."* Train = a random
**all 2.3 M training visits** in random order, read for as long as Kaggle's 12 h limit allows (one pass at most,
so every visit is seen once; if time runs out, the part reached is a random sample); validation and test = **all** visits, the same shoppers
every other model is scored on.

**Output.** `roberta_val.npy`, `roberta_test.npy` (chance to come back and buy, in the row order of
05_evaluation), `history.json`, learning curve. The comparison itself (AUC, PR-AUC, money, bootstrap) runs on the Mac
in `scripts/evaluate_roberta.py` with the same functions as every other model.

**Owner.** Main model / comparison."""),
("code", """SMOKE = False          # True = a 10-minute test run on a small slice (checks the code before the long run)
ON_MAC = False         # True = backup run on the Mac's GPU (MPS): fewer training visits, no 16-bit training
TRAIN_LIMIT = None     # None = all training visits (they are stored in random order, so the first N are a random sample)
SEED = 42
MODEL_NAME = "roberta-large"
MAX_LEN = 320          # RoBERTa tokens per visit (texts keep the last 30 clicks; p99 is about 270 tokens)
BATCH = 64             # 32 per T4
LR = 1e-5              # standard for RoBERTa-large fine-tuning (Liu et al. 2019 used 1e-5 to 3e-5)
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 1000    # learning rate rises for the first 1,000 steps, then falls linearly to 0 at the planned last step
EPOCHS = 1             # at most one pass over the 2.3 M training visits
CHECK_EVERY = 2000     # steps between validation checks (on VAL_CHECK_N validation visits)
VAL_CHECK_N = 20_000
TRAIN_HOURS = 9.0      # training time budget; scoring 583k visits + setup must still fit in Kaggle's 12 h
PLAN_AFTER = 300       # after this many steps, measure speed and plan how many steps fit in TRAIN_HOURS"""),
("code", """import copy, glob, json, math, os, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

set_seed()
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(torch.cuda.device_count(), "x", torch.cuda.get_device_name(0))
elif ON_MAC and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple GPU (MPS)")
else:
    raise SystemExit("No GPU: on Kaggle set Accelerator = GPU T4 x2")

path = (glob.glob("/kaggle/input/**/visits_text.parquet", recursive=True) or [os.environ.get("VISITS_TEXT", "")])[0]
data = pd.read_parquet(path)
if TRAIN_LIMIT:
    data = pd.concat([data[data["split"] == "train"].head(TRAIN_LIMIT), data[data["split"] != "train"]])
if SMOKE:
    data = pd.concat([data[data["split"] == "train"].head(20_000), data[(data["split"] != "train") & (data["row"] < 5_000)]])
    CHECK_EVERY, VAL_CHECK_N, TRAIN_HOURS, PLAN_AFTER, WARMUP_STEPS = 100, 2_000, 0.05, 50, 50
print(data.groupby("split")["label"].agg(["count", "mean"]).round(4))"""),
("code", """tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def encode(texts, chunk=100_000):
    # Texts -> token ids (int32, padded to MAX_LEN). The attention mask is later rebuilt as ids != pad.
    ids = torch.full((len(texts), MAX_LEN), tokenizer.pad_token_id, dtype=torch.int32)
    for i in range(0, len(texts), chunk):
        enc = tokenizer(list(texts[i:i + chunk]), max_length=MAX_LEN, truncation=True, padding="max_length", return_tensors="pt")
        ids[i:i + chunk] = enc["input_ids"].to(torch.int32)
    return ids

tensors = {}
for split in ("train", "valid", "test"):
    part = data[data["split"] == split]
    if split != "train":
        part = part.sort_values("row")       # valid / test in the row order of 05_evaluation
    ids = encode(part["text"].to_numpy())
    lengths = (ids != tokenizer.pad_token_id).sum(1).numpy()
    tensors[split] = (ids, torch.as_tensor(lengths), torch.tensor(part["label"].to_numpy(), dtype=torch.float32), part["row"].to_numpy())
    print(f"{split:6s} {len(part):8,} visits | tokens p50 {np.median(lengths):.0f}, p99 {np.quantile(lengths, .99):.0f}, "
          f"cut at {MAX_LEN}: {(lengths >= MAX_LEN).mean():.2%}")
print(tokenizer.convert_ids_to_tokens(tensors["train"][0][0][:20].long()))"""),
("md", """**Loaders.** As in the course (`make_loader` with `TensorDataset` / `DataLoader`). One addition for speed: batches are
made of visits of similar length (shuffled in chunks), and every batch is cut to its longest visit, so the GPU does
not compute on padding. It changes nothing about what the model sees."""),
("code", """def length_batches(lengths, batch_size, shuffle, seed=SEED):
    order = np.arange(len(lengths))
    if shuffle:
        order = np.random.default_rng(seed).permutation(order)
        chunk = batch_size * 100
        order = np.concatenate([c[np.argsort(lengths[c], kind="stable")] for c in np.split(order, range(chunk, len(order), chunk))])
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        return [batches[i] for i in np.random.default_rng(seed + 1).permutation(len(batches))]
    order = np.argsort(lengths, kind="stable")
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]

def make_loader(split, batch_size, shuffle=False, rows=None, seed=SEED):
    ids, lengths, y, _ = tensors[split]
    if rows is not None:
        ids, lengths, y = ids[rows], lengths[rows], y[rows]
    dataset = TensorDataset(ids, lengths, y)
    return DataLoader(dataset, batch_sampler=length_batches(lengths.numpy(), batch_size, shuffle, seed))

def trim(ids, lengths):
    # Cut the batch to its longest visit; attention mask: 1 = real token, 0 = padding
    ids = ids[:, :int(lengths.max())].to(device, non_blocking=True).long()
    return ids, (ids != tokenizer.pad_token_id).long()

check_rows = np.sort(np.random.default_rng(SEED).choice(len(tensors["valid"][2]), VAL_CHECK_N, replace=False))
train_loader = make_loader("train", BATCH, shuffle=True)
check_loader = make_loader("valid", 256, rows=check_rows)
print(len(train_loader), "training steps per epoch")"""),
("code", """model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(device)
# Memory saver: keep only each block's input during the forward pass and recompute the rest in the backward pass
# (about 30% slower, but a batch of the longest visits no longer overflows a 16 GB GPU)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)      # two T4s: each takes half of every batch

loss_function = nn.BCEWithLogitsLoss()   # same loss as our models
no_decay = ("bias", "LayerNorm.weight")
groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": WEIGHT_DECAY},
          {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
optimizer = torch.optim.AdamW(groups, lr=LR)
total_steps = EPOCHS * len(train_loader)
plan = {"steps": total_steps}           # replaced after PLAN_AFTER steps by the number of steps that fit in TRAIN_HOURS

def lr_factor(s):
    if s < WARMUP_STEPS:
        return (s + 1) / WARMUP_STEPS
    return max(0.0, (plan["steps"] - s) / max(1, plan["steps"] - WARMUP_STEPS))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")   # 16-bit numbers on the GPU: about 2x faster on T4

def logits_of(ids, mask):
    # 16-bit on Kaggle's GPU; on the Mac only when scoring (training in 16-bit there has no loss scaling)
    half = device.type == "cuda" or (device.type == "mps" and not model.training)
    with torch.autocast(device.type, dtype=torch.float16, enabled=half):
        return model(input_ids=ids, attention_mask=mask).logits.squeeze(-1).float()

@torch.no_grad()
def predict(loader):
    model.eval()
    out = np.zeros(len(loader.dataset), dtype=np.float32)
    for batch_rows, (ids, mask, _) in zip(loader.batch_sampler, loader):
        out[batch_rows] = torch.sigmoid(logits_of(*trim(ids, mask))).cpu().numpy()
    return out

def evaluate(loader):
    y = loader.dataset.tensors[2].numpy()
    p = np.clip(predict(loader), 1e-7, 1 - 1e-7)
    loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return loss, average_precision_score(y, p), roc_auc_score(y, p)"""),
("md", """**Training** (the course loop, chapter5 c21: forward pass, loss, backward pass, optimizer step), plus three standard
fine-tuning pieces: a learning rate that rises for the first 1,000 steps and then falls to 0 at the last step that
fits in the time budget (measured after the first 300 steps), gradient clipping at 1
(Week 6 s31), and 16-bit arithmetic. Every 1,000 steps it checks 20,000 validation visits and keeps the weights with
the lowest validation loss (as `train_model` does per epoch)."""),
("code", """history = {"step": [], "train_loss": [], "val_loss": [], "val_pr_auc": [], "val_auc": []}
best_loss, best_state, step, start = float("inf"), None, 0, time.time()
running, rows, stop = 0.0, 0, False
for epoch in range(EPOCHS):
    for ids, mask, y in train_loader:
        model.train()
        ids, mask = trim(ids, mask)
        y = y.to(device)
        optimizer.zero_grad()
        loss = loss_function(logits_of(ids, mask), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        running += loss.item() * len(y); rows += len(y); step += 1
        hours = (time.time() - start) / 3600
        if step == PLAN_AFTER:
            sec_per_step = (time.time() - start) / step
            plan["steps"] = min(total_steps, int(0.95 * TRAIN_HOURS * 3600 / sec_per_step))
            print(f"{sec_per_step:.2f} s per step -> planning {plan['steps']:,} of {total_steps:,} steps "
                  f"({plan['steps'] * BATCH:,} training visits)", flush=True)
        last = step >= plan["steps"] or hours > TRAIN_HOURS
        if step % CHECK_EVERY == 0 or last:
            val_loss, val_pr, val_auc = evaluate(check_loader)
            for k, v in zip(history, (step, running / rows, val_loss, val_pr, val_auc)):
                history[k].append(v)
            print(f"step {step:5d}/{total_steps} | {hours:.2f} h | train loss {running / rows:.4f} | "
                  f"val loss {val_loss:.4f} | val PR-AUC {val_pr:.3f} | val AUC {val_auc:.3f}", flush=True)
            running, rows = 0.0, 0
            if val_loss < best_loss:
                best_loss, best_step = val_loss, step
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            if last:
                print(f"Stopped after {step:,} of {total_steps:,} steps ({min(step * BATCH, total_steps * BATCH):,} training visits)"); stop = True; break
    if stop:
        break
model.load_state_dict(best_state)
history.update({"best_step": best_step, "steps_done": step, "total_steps": total_steps, "planned_steps": plan["steps"],
                "train_visits_seen": min(step * BATCH, len(train_loader.dataset)), "train_hours": (time.time() - start) / 3600})
print("best step", best_step)"""),
("code", """fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(history["step"], history["train_loss"], marker="o", label="train")
ax[0].plot(history["step"], history["val_loss"], marker="o", label="validation (20k visits)")
ax[0].set(xlabel=f"training step (batch of {BATCH})", ylabel="binary cross-entropy", title="Learning curve"); ax[0].legend()
ax[1].plot(history["step"], history["val_pr_auc"], marker="o", color="C2")
ax[1].axhline(tensors["valid"][2].mean().item(), ls="--", color="grey", label="random")
ax[1].set(xlabel="training step", ylabel="PR-AUC", title="Validation PR-AUC"); ax[1].legend()
plt.tight_layout(); plt.savefig("learning_curve.png", dpi=130); plt.show()"""),
("md", "**Scoring all validation and test visits** (saved in the row order of 05_evaluation)."),
("code", """t0 = time.time()
for split, name in (("valid", "val"), ("test", "test")):
    loader = make_loader(split, 256)
    scores = predict(loader)
    row = tensors[split][3]
    assert (row == np.arange(len(row))).all()
    np.save(f"roberta_{name}.npy", scores)
    y = tensors[split][2].numpy()
    history[f"full_{name}_pr_auc"] = float(average_precision_score(y, scores))
    history[f"full_{name}_auc"] = float(roc_auc_score(y, scores))
    print(f"{split:6s} {len(scores):,} visits | AUC {history[f'full_{name}_auc']:.4f} | PR-AUC {history[f'full_{name}_pr_auc']:.4f} | {time.time() - t0:.0f} s")
history["config"] = {k: globals()[k] for k in ("SEED", "MODEL_NAME", "MAX_LEN", "BATCH", "LR", "WEIGHT_DECAY", "WARMUP_STEPS", "EPOCHS", "CHECK_EVERY", "VAL_CHECK_N", "TRAIN_HOURS", "PLAN_AFTER")}
history["train_visits_available"] = len(tensors["train"][2])
json.dump(history, open("history.json", "w"), indent=2)
print("saved roberta_val.npy, roberta_test.npy, history.json, learning_curve.png")"""),
]


def cell(kind, text):
    src = text.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": src}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


nb = {"cells": [cell(k, t) for k, t in cells], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
nb_path = ROOT / "notebooks" / "08_roberta_finetune.ipynb"
nb_path.write_text(json.dumps(nb, indent=1))

VARIANTS = [("roberta_kernel", KERNEL, False, 42), ("roberta_smoke", KERNEL.replace("finetune", "smoke"), True, 42),
            ("roberta_s43", KERNEL + "-s43", False, 43), ("roberta_s44", KERNEL + "-s44", False, 44)]
for folder, kernel, smoke, seed in VARIANTS:
    kernel_dir = ROOT / "kaggle" / folder
    kernel_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, indent=1)
    if smoke:
        text = text.replace("SMOKE = False", "SMOKE = True", 1)
    text = text.replace("SEED = 42", f"SEED = {seed}", 1)
    (kernel_dir / "08_roberta_finetune.ipynb").write_text(text)
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": kernel, "title": kernel.split("/")[1], "code_file": "08_roberta_finetune.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [DATASET], "competition_sources": [], "kernel_sources": []}, indent=2))
(ROOT / "kaggle" / "roberta_data" / "dataset-metadata.json").write_text(json.dumps({
    "title": "nudge-roberta-visits", "id": DATASET, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
print("wrote", nb_path, "and", kernel_dir)
