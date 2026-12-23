#!/usr/bin/env bash
# Round-13 part B (docs/EXPERIMENT_SELECTION_ROUND13.md), run on the GPU host as root: train the
# execution-free verifier on training-repository attempts, score the six held-out evaluation
# pools, and compare its picks with the frozen finish rule. No rollouts, no vLLM.
# Refuses to start if the GPU already runs a process this script did not start.
set -euo pipefail
ML=/root/autodl-tmp/coding-agent-rl
AGENT=/opt/coding-agent
CODE=$AGENT/coding-agent-rl
BASE=$ML/models/Qwen2.5-Coder-1.5B-Instruct
RECORDS=$ML/verifier-data-20261221/records        # scripts/extract_attempts.py, 2026-12-21
LEDGERS=$CODE/docs/data/selection13
OUT=$ML/outputs/round13
PY=$ML/env/bin/python
for path in "$BASE/config.json" "$RECORDS/round10-eval-grpo.jsonl" "$LEDGERS/round10_eval.jsonl"; do
  [ -s "$path" ] || { echo "missing: $path" >&2; exit 1; }
done
[ ! -e "$OUT/verifier" ] || { echo "$OUT/verifier exists; not overwriting" >&2; exit 1; }
mkdir -p "$OUT"
STEPS_LOG=$OUT/steps.jsonl

if pgrep -f "^bash $CODE/scripts/autodl/(round1_rft|round2_grpo|round3_grpo|round4_labels_ab|round5_grpo|round6_labels_sft|round7_grpo|round8_grpo|round9_eval|round10_fresh_tasks|round11_seed|round12_3b|round13_verifier|round14_sealed|round15_sealed_grpo|grpo_pilot|bench|replicate_eval)\.sh" | grep -qvx "$$"; then
  echo "another experiment script of this project is running; not starting." >&2
  exit 1
fi
if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; then
  echo "GPU already runs another process; not starting." >&2
  exit 1
fi

step() {  # step <name> <command...>: run, time and log one stage
  local name=$1; shift
  local started=$(date +%s)
  echo "== $name $(date -u +%FT%TZ)"
  "$@"
  printf '{"step": "%s", "seconds": %d, "finished": "%s"}\n' "$name" $(( $(date +%s) - started )) "$(date -u +%FT%TZ)" >> "$STEPS_LOG"
}

step train-verifier env PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/train_verifier.py" \
  --base-model "$BASE" --records "$RECORDS" --output "$OUT/verifier"
pools=()
for pool in round10_eval round4_relabel_sft round5_eval round7_eval round8_eval round9_eval; do
  pools+=("$pool=$LEDGERS/$pool.jsonl")
done
select_pools() {
  PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/select_candidates.py" "${pools[@]}" --scores "$OUT/verifier/scores.jsonl" \
    --baseline finished_first --selector top_score --selector finished_top_score --selector majority \
    --selector finished_nonempty --selector uniform > "$OUT/selection.jsonl"
}
step select select_pools
echo "== round 13 done $(date -u +%FT%TZ)"
