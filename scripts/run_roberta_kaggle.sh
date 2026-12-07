#!/bin/zsh
# Uploads the visit sentences as a PRIVATE Kaggle dataset, runs the 10-minute smoke test on a T4 GPU,
# and if it succeeds starts the full RoBERTa-large fine-tune (up to ~11 h). Run from the repo root.
set -e
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle; [ -x $K ] || K=/Users/kriksciunas/hostinger_presentation_project/.venv/bin/kaggle

if ! $K datasets status kriksciunas/nudge-roberta-visits 2>/dev/null | grep -qi ready; then
  $K datasets create -p kaggle/roberta_data          # private by default
  until $K datasets status kriksciunas/nudge-roberta-visits 2>/dev/null | grep -qi ready; do sleep 20; done
fi
echo "dataset ready"

$K kernels push -p kaggle/roberta_smoke --accelerator NvidiaTeslaT4
until $K kernels status kriksciunas/nudge-08-roberta-smoke | grep -qiE "complete|error|cancel"; do sleep 30; done
$K kernels status kriksciunas/nudge-08-roberta-smoke
mkdir -p results/roberta_smoke && $K kernels output kriksciunas/nudge-08-roberta-smoke -p results/roberta_smoke -o
$K kernels status kriksciunas/nudge-08-roberta-smoke | grep -qi complete || { echo "SMOKE FAILED: see results/roberta_smoke"; exit 1; }

$K kernels push -p kaggle/roberta_kernel --accelerator NvidiaTeslaT4
echo "full run started: https://www.kaggle.com/code/kriksciunas/nudge-08-roberta-finetune"
