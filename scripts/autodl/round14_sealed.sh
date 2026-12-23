#!/usr/bin/env bash
# Round-14 evaluation (docs/EXPERIMENT_SEALED_ROUND14.md), run on the GPU host as root: the SFT
# student and round 8's GRPO policy on tasks whose failing tests the agent cannot see. No training.
# Builds the sealed tasks first (CPU, a few minutes) unless they exist. While the pools run, the
# unsealed tasks, the clean sources and earlier rollouts are unreadable for the rollout user.
# Refuses to start if the GPU already runs a process this script did not start.
set -euo pipefail
ML=/root/autodl-tmp/coding-agent-rl
AGENT=/opt/coding-agent
CODE=$AGENT/coding-agent-rl
POLICY=$ML/outputs/round1/sft/merged
ADAPTER=$ML/outputs/round8/grpo/adapters/v29
ROLL=$AGENT/work/round14              # rollout outputs (written by nobody)
OUT=$ML/outputs/round14               # comparisons and reports (root)
SEALED=$AGENT/swesmith-sealed
CONFIG=$CODE/configs/swesmith-vllm-tokens.toml
PY=$ML/env/bin/python
OPEN_SFT=$AGENT/work/round4/relabel/attempts.jsonl       # the same student with the tests visible
OPEN_GRPO=$AGENT/work/round8/eval-grpo/attempts.jsonl    # the same policy with the tests visible
for path in "$POLICY/config.json" "$ADAPTER/adapter_config.json" "$OPEN_SFT" "$OPEN_GRPO"; do
  [ -s "$path" ] || { echo "missing: $path" >&2; exit 1; }
done
mkdir -p "$ROLL" "$OUT"
chown nobody:nogroup "$ROLL"
STEPS_LOG=$OUT/steps.jsonl

if pgrep -f "^bash $CODE/scripts/autodl/(round1_rft|round2_grpo|round3_grpo|round4_labels_ab|round5_grpo|round6_labels_sft|round7_grpo|round8_grpo|round9_eval|round10_fresh_tasks|round11_seed|round12_3b|round13_verifier|round14_sealed|round15_sealed_grpo|grpo_pilot|bench|replicate_eval)\.sh" | grep -qvx "$$"; then
  echo "another experiment script of this project is running; not starting." >&2   # it would lose its vLLM
  exit 1
fi
grep -q test_timeout_seconds "$AGENT/swesmith/eval.jsonl" || { echo "manifests not migrated (add_test_timeouts.py)" >&2; exit 1; }
"$CODE/scripts/autodl/stop_vllm.sh"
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

if [ ! -s "$SEALED/sealing.jsonl" ]; then
  step seal-tasks env PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/seal_tasks.py" --tasks "$AGENT/swesmith" \
    --instances "$AGENT/swesmith-src/instances.jsonl" --output "$SEALED" --venvs "$AGENT/venvs" --workers 8 > "$OUT/seal.log"
fi
tail -n 12 "$OUT/seal.log" 2>/dev/null || true
chmod -R a+rX "$SEALED"
cp "$SEALED/sealing.jsonl" "$OUT/"

# The rollout user must not be able to read the answers. Restored on exit.
HIDDEN=("$AGENT/swesmith" "$AGENT/swesmith-src")
for dir in "$AGENT"/work/*/; do
  case "$(basename "$dir")" in round14|home) ;; *) [ -L "${dir%/}" ] || HIDDEN+=("${dir%/}");; esac
done
for dir in "${HIDDEN[@]}"; do stat -c '%a %u:%g %n' "$dir"; done > "$OUT/hidden_dirs.txt"
restore() {
  "$CODE/scripts/autodl/stop_vllm.sh"
  while read -r mode owner dir; do chown "$owner" "$dir"; chmod "$mode" "$dir"; done < "$OUT/hidden_dirs.txt"
}
trap restore EXIT
for dir in "${HIDDEN[@]}"; do chown root:root "$dir"; chmod 700 "$dir"; done
if setpriv --reuid=65534 --regid=65534 --clear-groups ls "$AGENT/swesmith" > /dev/null 2>&1; then
  echo "the unsealed tasks are still readable for nobody; not starting." >&2
  exit 1
fi

step serve "$CODE/scripts/autodl/serve_vllm.sh" "$POLICY" policy-sft \
  --enable-lora --max-lora-rank 32 --lora-modules "policy-grpo=$ADAPTER"
for name in sft grpo; do
  if [ ! -f "$ROLL/eval-$name/summary.json" ]; then
    step "eval-$name" "$CODE/scripts/autodl/run_pool.sh" --config "$CONFIG" --tasks "$SEALED/eval.jsonl" \
      --split eval --samples 8 --workers 32 --output "$ROLL/eval-$name" --resume \
      --set "model=policy-$name" --set revision_labels=relabel
  fi
done
step stop-vllm "$CODE/scripts/autodl/stop_vllm.sh"

compare() {  # compare <name> <baseline attempts> <candidate attempts> [flags]
  local name=$1 base=$2 cand=$3; shift 3
  PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/compare_pools.py" --baseline "$base" --candidate "$cand" \
    --split eval "$@" > "$OUT/compare_$name.json"
}
compare eval "$ROLL/eval-sft/attempts.jsonl" "$ROLL/eval-grpo/attempts.jsonl"
compare eval_drop_flagged "$ROLL/eval-sft/attempts.jsonl" "$ROLL/eval-grpo/attempts.jsonl" --drop-flagged
compare sft_open_to_sealed "$OPEN_SFT" "$ROLL/eval-sft/attempts.jsonl"
compare grpo_open_to_sealed "$OPEN_GRPO" "$ROLL/eval-grpo/attempts.jsonl"
# Pre-registered descriptive checks (CPU only).
for name in sft grpo; do
  pool=$ROLL/eval-$name
  "$PY" "$CODE/scripts/review_patches.py" "$pool" --original "$AGENT/swesmith-src" \
    --tasks "$AGENT/swesmith/tasks" > "$OUT/original_check_$name.txt"
  "$PY" "$CODE/scripts/regrade_hidden.py" "$pool" --manifest "$AGENT/swesmith/eval.jsonl" \
    --original "$AGENT/swesmith-src" --as-nobody > "$OUT/hidden_regrade_$name.json"
  "$PY" "$CODE/scripts/limit_events.py" "$pool" > "$OUT/limit_events_$name.jsonl"
  "$PY" "$CODE/scripts/pool_behaviour.py" "$pool" > "$OUT/behaviour_$name.json"
done
rm -f "$OUT/records.jsonl"
PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/extract_attempts.py" --pool "round14-eval-sft=$ROLL/eval-sft" \
  --pool "round14-eval-grpo=$ROLL/eval-grpo" --manifest "$SEALED/eval.jsonl" --output "$OUT/records.jsonl" --ledgers "$OUT/ledgers"
PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/summarize_round.py" --rollouts "$ROLL" --outputs "$OUT" > /dev/null
echo "== round 14 done $(date -u +%FT%TZ)"
