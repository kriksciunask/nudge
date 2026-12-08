#!/bin/zsh
# Waits for the full Kaggle run (already pushed), downloads it into results/roberta/s42 and scores it.
cd "$(dirname "$0")/.."
K=/Users/kriksciunas/hostinger_presentation_project/.venv/bin/kaggle
PY=/Users/kriksciunas/hostinger_presentation_project/.venv/bin/python
LOG=results/roberta_babysit.log; SLUG=kriksciunas/nudge-08-roberta-finetune
log() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
log "watching $SLUG (full run, pushed 23:5x by run_roberta_kaggle.sh)"
for i in $(seq 1 100); do   # up to ~16 h
  s=$($K kernels status $SLUG 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*' | sed 's/.*\.//')
  case $s in COMPLETE|ERROR|CANCEL*) break ;; esac
  sleep 600
done
log "$SLUG $s"
mkdir -p results/roberta/s42
n=0; until $K kernels output $SLUG -p results/roberta/s42 -o >> $LOG 2>&1; do n=$((n+1)); [ $n -ge 30 ] && break; sleep 60; done
if [ -f results/roberta/s42/roberta_test.npy ]; then
  $PY scripts/evaluate_roberta.py results/roberta > results/roberta_eval.log 2>&1 && log "scored full run: results/roberta_*.csv" || log "scoring FAILED, see results/roberta_eval.log"
else log "no scores downloaded"; fi
