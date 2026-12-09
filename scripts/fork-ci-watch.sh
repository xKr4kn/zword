#!/usr/bin/env bash
# Push, then run this: make sure a run exists for HEAD (draft PR first, then an
# explicit dispatch when the push trigger produced nothing), watch it with a
# hard timeout, and print a compact failure digest.
#
# Usage: scripts/fork-ci-watch.sh
# Env:   FORK_CI_REPO (default xKr4kn/zword)
#        FORK_CI_WORKFLOW (default fork-ci.yml)
#        FORK_CI_TIMEOUT (seconds, default 1800)
set -euo pipefail

REPO="${FORK_CI_REPO:-xKr4kn/zword}"
WORKFLOW="${FORK_CI_WORKFLOW:-fork-ci.yml}"
TIMEOUT="${FORK_CI_TIMEOUT:-1800}"

branch="$(git branch --show-current)"
sha="$(git rev-parse HEAD)"
if [ -z "$branch" ]; then
  echo "detached HEAD; push a branch first" >&2
  exit 2
fi

# A draft PR fires the pull_request trigger even when the fork's push trigger
# is dead. main has no PR to open.
if [ "$branch" != "main" ]; then
  if ! gh pr view "$branch" -R "$REPO" --json number --jq .number >/dev/null 2>&1; then
    gh pr create --draft --fill -R "$REPO" --base main --head "$branch" >/dev/null
    echo "opened a draft PR for $branch"
  fi
fi

find_run() {
  gh run list -R "$REPO" -w "$WORKFLOW" --commit "$sha" \
    --json databaseId,status,url --jq '.[0] // empty' 2>/dev/null || true
}

run=""
for _ in $(seq 1 10); do
  run="$(find_run)"
  [ -n "$run" ] && break
  sleep 2
done

if [ -z "$run" ]; then
  echo "no $WORKFLOW run for $sha after 20s; dispatching on $branch"
  gh workflow run "$WORKFLOW" -R "$REPO" --ref "$branch"
  for _ in $(seq 1 30); do
    run="$(find_run)"
    [ -n "$run" ] && break
    sleep 2
  done
fi

if [ -z "$run" ]; then
  echo "no $WORKFLOW run exists for $sha; is the workflow registered?" >&2
  exit 1
fi

id="$(printf '%s' "$run" | python3 -c 'import json,sys; print(json.load(sys.stdin)["databaseId"])')"
url="$(printf '%s' "$run" | python3 -c 'import json,sys; print(json.load(sys.stdin)["url"])')"
echo "watching $url"

set +e
if command -v timeout >/dev/null 2>&1; then
  timeout "$TIMEOUT" gh run watch "$id" -R "$REPO" --exit-status
else
  gh run watch "$id" -R "$REPO" --exit-status
fi
status=$?
set -e

if [ "$status" -ne 0 ]; then
  echo "run failed or timed out (exit $status); failed log tail:"
  gh run view "$id" -R "$REPO" --log-failed 2>/dev/null | tail -n 120 || true
fi
exit "$status"
