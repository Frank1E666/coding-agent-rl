#!/usr/bin/env bash
# Round-15 GRPO (docs/EXPERIMENT_SEALED_ROUND15.md), run on the GPU host as root: round 8's run
# again (fresh LoRA on the round-1 SFT student, seed 1, prefix packing, relabelling, --pipeline)
# on sealed tasks, whose failing tests the agent cannot see, with the rollout-health guard on.
# Evaluates the adapter final.json names on the sealed held-out split with 8 samples per task
# against round 14's pool of the SFT student. Needs round 14 (sealed tasks and both baselines).
# Hyperparameters come from the frozen protocol through the environment.
# Refuses to start if the GPU already runs a process this script did not start.
set -euo pipefail
ML=/root/autodl-tmp/coding-agent-rl
AGENT=/opt/coding-agent
CODE=$AGENT/coding-agent-rl
POLICY=$ML/outputs/round1/sft/merged
ROLL=$AGENT/work/round15              # rollout outputs (written by nobody)
OUT=$ML/outputs/round15               # adapters, metrics, comparisons (root)
CONFIG=$CODE/configs/swesmith-vllm-tokens.toml
PY=$ML/env/bin/python
: "${STEPS:?set by the protocol}" "${MAX_MINUTES:?}" "${LR:?}" "${TURNS_PER_ATTEMPT:?}" "${MINIBATCHES:?}" "${SEED:?}"
SEALED=$AGENT/swesmith-sealed
BASELINE=$AGENT/work/round14/eval-sft/attempts.jsonl     # the SFT student on the sealed split
OPEN_TRAINED=$AGENT/work/round14/eval-grpo/attempts.jsonl # round 8's policy on the sealed split
for path in "$SEALED/sealing.jsonl" "$BASELINE" "$OPEN_TRAINED"; do [ -s "$path" ] || { echo "missing: $path" >&2; exit 1; }; done
mkdir -p "$ROLL/grpo" "$OUT"
chown nobody:nogroup "$ROLL" "$ROLL/grpo"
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
echo "sealed pipeline seed=$SEED steps<=$STEPS minutes<=$MAX_MINUTES baseline=$BASELINE"

# The rollout user must not be able to read the answers. Restored on exit.
HIDDEN=("$AGENT/swesmith" "$AGENT/swesmith-src")
for dir in "$AGENT"/work/*/; do
  case "$(basename "$dir")" in round15|home) ;; *) [ -L "${dir%/}" ] || HIDDEN+=("${dir%/}");; esac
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

step() {  # step <name> <command...>: run, time and log one stage
  local name=$1; shift
  local started=$(date +%s)
  echo "== $name $(date -u +%FT%TZ)"
  "$@"
  printf '{"step": "%s", "seconds": %d, "finished": "%s"}\n' "$name" $(( $(date +%s) - started )) "$(date -u +%FT%TZ)" >> "$STEPS_LOG"
}

# Training tasks: train-split tasks the teacher solved at least once in round 1 (as in rounds 2 to 8), sealed.
"$PY" - "$AGENT/work/round1/teacher-train/attempts.jsonl" "$SEALED/train.jsonl" "$OUT/tasks.jsonl" <<'EOF'
import json, os, sys
attempts, manifest, output = sys.argv[1:]
solved = {row["task_id"] for row in map(json.loads, open(attempts)) if row["resolved"]}
base = os.path.dirname(manifest)
rows = [{**row, "repo": os.path.join(base, row["repo"]), "verifier": os.path.join(base, row["verifier"])}
        for row in map(json.loads, open(manifest)) if row["id"] in solved]
with open(output, "w") as stream:
    stream.writelines(json.dumps(row) + "\n" for row in rows)
print(f"{len(rows)} train tasks the teacher solved at least once")
EOF

if [ ! -f "$OUT/grpo/final.json" ]; then
  step serve-policy env GPU_UTIL=0.45 "$CODE/scripts/autodl/serve_vllm.sh" "$POLICY" policy-base \
    --enable-lora --max-lora-rank 32 --max-loras 2
  step grpo env PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/grpo_harness.py" --base-model "$POLICY" \
    --tasks "$OUT/tasks.jsonl" --config "$CONFIG" --output "$OUT/grpo" --rollouts "$ROLL/grpo" \
    --steps "$STEPS" --max-minutes "$MAX_MINUTES" --tasks-per-step 8 --group 8 --workers 32 \
    --turns-per-attempt "$TURNS_PER_ATTEMPT" --minibatches "$MINIBATCHES" --lr "$LR" --max-len 32768 \
    --seed "$SEED" --pack-turns --pipeline --halt-invalid-share 0.04 --halt-patience 2 \
    --rollout-set "revision_labels=relabel"
fi
FINAL=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["adapter"])' "$OUT/grpo/final.json")
echo "final adapter: $FINAL"

step serve-final "$CODE/scripts/autodl/serve_vllm.sh" "$POLICY" policy-base \
  --enable-lora --max-lora-rank 32 --lora-modules "policy-final=$FINAL"
if [ ! -f "$ROLL/eval-grpo/summary.json" ]; then
  step eval-grpo "$CODE/scripts/autodl/run_pool.sh" --config "$CONFIG" --tasks "$SEALED/eval.jsonl" \
    --split eval --samples 8 --workers 32 --output "$ROLL/eval-grpo" --resume \
    --set model=policy-final --set revision_labels=relabel
fi
step stop-vllm "$CODE/scripts/autodl/stop_vllm.sh"

compare() {  # compare <name> <baseline attempts> [flags]
  local name=$1 base=$2; shift 2
  PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/compare_pools.py" --baseline "$base" \
    --candidate "$ROLL/eval-grpo/attempts.jsonl" --split eval "$@" > "$OUT/compare_$name.json"
}
compare eval "$BASELINE"
compare eval_drop_flagged "$BASELINE" --drop-flagged
compare open_trained "$OPEN_TRAINED"
# Pre-registered descriptive checks (CPU only).
"$PY" "$CODE/scripts/review_patches.py" "$ROLL/eval-grpo" --original "$AGENT/swesmith-src" \
  --tasks "$AGENT/swesmith/tasks" > "$OUT/original_check.txt"
"$PY" "$CODE/scripts/regrade_hidden.py" "$ROLL/eval-grpo" --manifest "$AGENT/swesmith/eval.jsonl" \
  --original "$AGENT/swesmith-src" --as-nobody > "$OUT/hidden_regrade.json"
"$PY" "$CODE/scripts/limit_events.py" "$ROLL/eval-grpo" "$ROLL"/grpo/step-*[0-9] > "$OUT/limit_events.jsonl"
"$PY" "$CODE/scripts/pool_behaviour.py" "$ROLL/eval-grpo" "$ROLL"/grpo/step-*[0-9] > "$OUT/behaviour.json"
rm -f "$OUT/records.jsonl"
PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/extract_attempts.py" --pool "round15-eval-grpo=$ROLL/eval-grpo" \
  --manifest "$SEALED/eval.jsonl" --output "$OUT/records.jsonl" --ledgers "$OUT/ledgers"
PYTHONPATH="$CODE/src" "$PY" "$CODE/scripts/summarize_round.py" --rollouts "$ROLL" --outputs "$OUT" > /dev/null
echo "== round 15 done $(date -u +%FT%TZ)"
