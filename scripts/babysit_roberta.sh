#!/bin/zsh
# Overnight babysitter for the RoBERTa comparison (7-8 Dec). Log: results/roberta_babysit.log
#  Kaggle lane: smoke test -> full run seed 42 -> (if one run took <= 5.5 h) seeds 43, 44 -> download -> score.
#               A run still QUEUED after 60 min is pushed again. Network errors are retried.
#  Mac lane:    if the full Kaggle run has not started by MAC_AT (23:00), fine-tune on the Mac GPU on 100k visits.
cd "$(dirname "$0")/.."
K=/Users/kriksciunas/hostinger_presentation_project/.venv/bin/kaggle
PY=/Users/kriksciunas/hostinger_presentation_project/.venv/bin/python
LOG=results/roberta_babysit.log
MAC_AT=$(date -j -f "%Y-%m-%d %H:%M" "$(date +%Y-%m-%d) 23:00" +%s)
GIVE_UP=$(date -j -f "%Y-%m-%d %H:%M" "2026-12-08 20:00" +%s)   # no new Kaggle run after this (submission 9 Dec)
MAC_STARTED=${MAC_STARTED:-0}; SMOKE_RAN=0; FULL_RAN=0   # MAC_STARTED=1: Mac lane already started by hand
log() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $LOG; }
push() {   # Kaggle prints errors (e.g. "Maximum batch GPU session count of 2 reached") with exit code 0
  local out; out=$($K kernels push -p kaggle/$1 --accelerator NvidiaTeslaT4 2>&1); echo "$out" >> $LOG
  echo "$out" | grep -q "successfully pushed"
}
status() { $K kernels status $1 2>/dev/null | grep -o 'KernelWorkerStatus\.[A-Z_]*' | sed 's/.*\.//'; }

mac_lane() {
  if [ $MAC_STARTED = 0 ] && [ $FULL_RAN = 0 ] && [ $(date +%s) -ge $MAC_AT ]; then
    MAC_STARTED=1
    log "full Kaggle run has not started by 23:00 -> Mac backup: 100k training visits, 3 h training, then scoring"
    ( $PY scripts/run_roberta_mac.py results/roberta_mac/s42 100000 3.0 > results/roberta_mac.log 2>&1 \
      && $PY scripts/evaluate_roberta.py results/roberta_mac >> results/roberta_mac.log 2>&1 \
      && echo "$(date '+%m-%d %H:%M') Mac backup DONE" >> $LOG || echo "$(date '+%m-%d %H:%M') Mac backup FAILED" >> $LOG ) &
  fi
}

# run_kernel FOLDER SLUG MAX_HOURS -> 0 complete, 1 failed, 2 timed out
run_kernel() {
  local folder=$1 slug=$2 max=$3 pushed start s seen_running=0
  until push $folder; do log "$slug push refused (GPU slots busy?), retry in 10 min"; mac_lane; sleep 600; done
  pushed=$(date +%s); start=$pushed
  log "$slug pushed"
  while true; do
    sleep 120; mac_lane
    s=$(status $slug)
    case $s in
      COMPLETE) log "$slug COMPLETE after $(( ($(date +%s) - start) / 60 )) min"; return 0 ;;
      ERROR|CANCEL*) log "$slug $s"; return 1 ;;
      RUNNING) [ $seen_running = 0 ] && { seen_running=1; [ $folder = roberta_smoke ] && SMOKE_RAN=1; [ $folder = roberta_kernel ] && FULL_RAN=1; log "$slug RUNNING"; } ;;
      QUEUED) if [ $(( $(date +%s) - pushed )) -gt 3600 ]; then
                log "$slug still queued after 60 min -> push again"
                push $folder && log "pushed again"; pushed=$(date +%s)
              fi ;;
      "") ;;   # network hiccup
    esac
    [ $(( $(date +%s) - start )) -gt $(( max * 3600 )) ] && { log "$slug timed out"; return 2; }
  done
}

fetch() {   # fetch SLUG FOLDER
  mkdir -p $2
  local n=0
  until $K kernels output $1 -p $2 -o >> $LOG 2>&1; do n=$((n+1)); [ $n -ge 30 ] && break; sleep 60; done
  [ -f $2/roberta_test.npy ] && log "downloaded $2" || { log "no scores in $2"; return 1; }
}

log "babysitter started"
for attempt in 1 2 3 4 5 6; do
  run_kernel roberta_smoke kriksciunas/nudge-08-roberta-smoke 6 && break
  log "smoke attempt $attempt did not complete"; fetch kriksciunas/nudge-08-roberta-smoke results/roberta_smoke
  [ $SMOKE_RAN = 1 ] && { log "smoke RAN and failed: code bug, stopping Kaggle lane"; wait; exit 1; }
  [ $(date +%s) -ge $GIVE_UP ] && { log "giving up on Kaggle"; wait; exit 1; }
done
fetch kriksciunas/nudge-08-roberta-smoke results/roberta_smoke || { wait; exit 1; }

t0=$(date +%s)
run_kernel roberta_kernel kriksciunas/nudge-08-roberta-finetune 16 || { log "full run failed"; fetch kriksciunas/nudge-08-roberta-finetune results/roberta/s42; wait; exit 1; }
fetch kriksciunas/nudge-08-roberta-finetune results/roberta/s42
$PY scripts/evaluate_roberta.py results/roberta > results/roberta_eval.log 2>&1 && log "scored seed 42 (results/roberta_*.csv)"
hours=$(( ($(date +%s) - t0) / 3600 ))
for seed in 43 44; do
  if [ $hours -le 5 ] && [ $(date +%s) -lt $GIVE_UP ]; then
    run_kernel roberta_s$seed kriksciunas/nudge-08-roberta-finetune-s$seed 12 && fetch kriksciunas/nudge-08-roberta-finetune-s$seed results/roberta/s$seed \
      && $PY scripts/evaluate_roberta.py results/roberta > results/roberta_eval.log 2>&1 && log "scored with seed $seed added"
  else
    log "skip seed $seed (seed-42 run took ${hours} h or too late)"
  fi
done
wait
log "babysitter DONE"
