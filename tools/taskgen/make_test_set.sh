#!/bin/bash
# Regenerate the drafts of test batch 3 into <out_dir>: bash tools/taskgen/make_test_set.sh <out_dir>
# Run from the repository root. PY overrides the interpreter (default: uv run python).
set -euo pipefail
OUT=${1:?usage: make_test_set.sh <out_dir>}
PY=${PY:-uv run python}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

# 1. ten rooms in parallel, seed 11
for spec in bedroom_c:8 living_c:8 office_c:8 dining_c:7 kids_room:7 hallway:7 studio_c:7 \
            meeting_room:7 library:7 guest_room:7; do
  rid=${spec%%:*}
  $PY "$HERE/build.py" "$OUT/out_$rid" "$spec" --seed=11 > "$OUT/log_$rid.txt" 2>&1 &
done
wait
# 2. dining_c reached only 4 of 7 within its attempt budget: four more from seed 23, numbered from 05
$PY "$HERE/build.py" "$OUT/out_dining_c" dining_c:4 --seed=23 --start=5 > "$OUT/log_dining_c_topup.txt" 2>&1

# 3. merge under the final room ids, fix wording, drop library_07's repeated last turn
$PY "$HERE/merge.py" "$OUT"
$PY "$HERE/polish.py" "$OUT/all"
$PY "$HERE/trim.py" "$OUT/all" library_07

# 4. review sheet (text + drafted gold per turn) and the difficulty profile
$PY "$HERE/review_sheet.py" "$OUT/all"
$PY "$HERE/stats_report.py" "$OUT/all" tasks
