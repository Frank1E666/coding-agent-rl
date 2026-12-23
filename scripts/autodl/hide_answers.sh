# shellcheck shell=bash
# Sourced by the drivers that run agents on sealed tasks (needs AGENT and CODE).
#
# Commands of the agent run as `nobody`, and so do the graders, so file permissions are the only
# thing between an agent and a file that shows a solution. hide_answers closes directories to
# everyone but root; restore_answers puts the recorded permissions back. The record is kept outside
# the round's own directories: a run that was killed leaves it behind, and the next one restores
# from it before it closes anything again.
ANSWERS_CLOSED=$AGENT/closed_dirs.txt

answer_dirs() {  # answer_dirs <current round>: every directory under AGENT that a rollout does not need
  # The list says what stays open. Unsealed tasks, sources, uploads, earlier code trees and rollouts are
  # closed without being named, and so is whatever a later round leaves behind.
  local dir
  printf '%s\n' "$CODE/docs" "$CODE/tasks" "$CODE/tests"
  for dir in "$AGENT"/*/ "$AGENT"/work/*/; do
    dir=${dir%/}
    case "${dir#"$AGENT"/}" in
      coding-agent-rl|swesmith-sealed|venvs|interp|python|tokenizers|work|work/home|"work/$1") ;;
      *) printf '%s\n' "$dir";;
    esac
  done
}

hide_answers() {  # hide_answers <directory...>
  local dir
  for dir in "$@"; do
    [ -d "$dir" ] && [ ! -L "$dir" ] || continue
    stat -c '%a %u:%g %n' "$dir" >> "$ANSWERS_CLOSED"
    chown root:root "$dir"
    chmod 700 "$dir"
    if setpriv --reuid=65534 --regid=65534 --clear-groups ls "$dir" > /dev/null 2>&1; then
      echo "still readable for the rollout user: $dir" >&2
      return 1
    fi
  done
}

restore_answers() {
  local mode owner dir failed=0
  [ -f "$ANSWERS_CLOSED" ] || return 0
  while read -r mode owner dir; do
    [ -d "$dir" ] || continue
    chown "$owner" "$dir" && chmod "$mode" "$dir" || failed=1
  done < "$ANSWERS_CLOSED"
  if [ "$failed" = 1 ]; then echo "some permissions were not restored; see $ANSWERS_CLOSED" >&2; return 1; fi
  rm -f "$ANSWERS_CLOSED"
}
