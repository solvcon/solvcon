#!/bin/bash
#
# Copyright (c) 2026, solvcon team <contact@solvcon.net>
# BSD 3-Clause License, see COPYING
#
# Re-run the jobs that GitHub cancelled because no hosted runner picked them
# up within 15 minutes. To run it by hand:
#
#   GITHUB_REPOSITORY=solvcon/solvcon RUN_ID=<id> DRY_RUN=true \
#     contrib/ci/rerun-unacquired.sh

set -euo pipefail

: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${RUN_ID:?RUN_ID is required}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
DRY_RUN="${DRY_RUN:-false}"

api="repos/$GITHUB_REPOSITORY"

skip() {
  echo "Run $RUN_ID: not re-running, $1"
  exit 0
}

IFS=$'\t' read -r status attempt event sha head_repo branch < <(
  gh api "$api/actions/runs/$RUN_ID" --jq '[.status, .run_attempt, .event,
    .head_sha, (.head_repository.full_name // "-"), (.head_branch // "-")]
    | @tsv')

[ "$status" = 'completed' ] || skip "its status is $status"
[ "$attempt" -lt "$MAX_ATTEMPTS" ] || skip "attempt $attempt is the last one"

jobs="$(gh api --paginate \
  "$api/actions/runs/$RUN_ID/attempts/$attempt/jobs?per_page=100" \
  --jq '.jobs[] | select(.conclusion | IN("failure", "timed_out", "cancelled"))
        | [.id, .conclusion, (.steps | length), .name] | @tsv')"
[ -n "$jobs" ] || skip 'no job failed'

# A superseded run also leaves cancelled jobs without steps, so only the
# annotation tells a lost runner apart.
while IFS=$'\t' read -r id conclusion steps name; do
  [ "$conclusion" = 'cancelled' ] && [ "$steps" -eq 0 ] \
    || skip "'$name' ended as $conclusion on its own"
  messages="$(gh api "$api/check-runs/$id/annotations" --jq '.[].message')"
  [[ "$messages" == *'not acquired by Runner'* ]] \
    || skip "'$name' was cancelled for another reason"
  echo "No runner picked up '$name'"
done <<< "$jobs"

# A re-run joins the concurrency group of its pull request, where it would
# cancel the run of a newer commit.
if [ "$event" = 'pull_request' ]; then
  head="$(gh api "repos/$head_repo/git/ref/heads/$branch" \
    --jq '.object.sha')" || skip "cannot read $head_repo $branch"
  [ "$head" = "$sha" ] || skip "$branch has moved on from $sha"
fi

if [ "$DRY_RUN" = 'true' ]; then
  echo "Run $RUN_ID: would re-run after attempt $attempt"
  exit 0
fi
gh api -X POST "$api/actions/runs/$RUN_ID/rerun-failed-jobs" > /dev/null
echo "Run $RUN_ID: re-running after attempt $attempt of $MAX_ATTEMPTS"

# vim: set ff=unix fenc=utf8 et sw=2 ts=2 sts=2:
