#!/usr/bin/env bash
# S61 migration zip verification. Run after build.sh completes.
# Steps: listing checks -> full test extraction (bsdtar verifies CRCs) ->
#        git fsck -> byte-compare spot checks -> quick pytest subset -> cleanup.
set -u
# Pin bsdtar: Git's GNU tar (first on PATH) cannot read zip and silently
# writes tars named .zip with -a -cf; System32's bsdtar handles both.
TAR=/c/Windows/System32/tar.exe
ZIP=/c/Users/Lucky/superagent_migration_ed49bf2.zip
VDIR=/c/Users/Lucky/sa_migration_verify
LIST=/c/superagent/runs/migration_s61/listing.txt
fail=0

echo "== 1. listing checks =="
"$TAR" -tf "$ZIP" > "$LIST" || { echo "LISTING FAILED"; exit 1; }
wc -l "$LIST"
for req in 'superagent/.git/HEAD' 'superagent/config.yaml' 'superagent/bench/hardware.json' \
  'superagent/model_cache_status.json' 'superagent/uv.lock' 'superagent/PLAN.md' \
  'superagent/runs/gate2a_s44b/coupon/hypotheses.jsonl' \
  'superagent/runs/gate2a_s44b/headlines/final/' \
  'superagent/runs/src_s46_practice/' 'sa_data/tasks/' 'sa_data/practice/tasks/'; do
  if grep -q "$req" "$LIST"; then echo "OK   $req"; else echo "MISS $req"; fail=1; fi
done
for bad in '__pycache__' '\.venv/' 'superagent/\.claude/' 'data\.tar' '/parts/' \
  'faults_s23_full/' 'runs/faults/' 'api_key' 'sa_vault' '\.pytest_cache'; do
  if grep -Eq "$bad" "$LIST"; then echo "LEAK $bad"; grep -E "$bad" "$LIST" | head -3; fail=1; else echo "CLEAN $bad"; fi
done

echo "== 2. test extraction to $VDIR =="
if [ -e "$VDIR" ]; then echo "verify dir already exists - refusing to touch it"; exit 1; fi
mkdir "$VDIR" || exit 1
"$TAR" -xf "$ZIP" -C "$VDIR" || { echo "EXTRACT FAILED"; fail=1; }

echo "== 3. git fsck + state =="
git -C "$VDIR/superagent" fsck --full 2>&1 | tail -3
git -C "$VDIR/superagent" log --oneline -1
git -C "$VDIR/superagent" status --porcelain | head -5
git -C "$VDIR/superagent" tag --list

echo "== 4. byte-compare spot checks =="
for f in config.yaml uv.lock bench/hardware.json model_cache_status.json \
  runs/gate2a_s44b/coupon/hypotheses.jsonl runs/gate2a_s44b/ledgers/in_vehicle_coupon_recommendation/llm_calls.jsonl \
  runs/src_s46_practice/p03/manifest.json; do
  if [ -e "/c/superagent/$f" ]; then
    if cmp -s "/c/superagent/$f" "$VDIR/superagent/$f"; then echo "SAME $f"; else echo "DIFF $f"; fail=1; fi
  fi
done
cmp -s /c/sa_data/tasks/in_vehicle_coupon_recommendation/C_test.npy "$VDIR/sa_data/tasks/in_vehicle_coupon_recommendation/C_test.npy" \
  && echo "SAME sa_data C_test.npy" || { echo "DIFF sa_data C_test.npy"; fail=1; }

echo "== 5. quick pytest subset (extracted tree, main venv interpreter) =="
(cd "$VDIR/superagent" && /c/superagent/.venv/Scripts/python.exe -m pytest tests/test_metrics.py -q 2>&1 | tail -3)

echo "== verdict: fail=$fail =="
exit $fail