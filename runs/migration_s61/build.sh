#!/usr/bin/env bash
# S61 migration zip build — recipe from DEVELOPMENT.md "MIGRATION PACKAGE" section.
# Input: runs/migration_s61/list.txt (paths relative to C:\, generated 2026-11-21).
# Output: C:\Users\Lucky\superagent_migration_ed49bf2.zip  (repo at HEAD ed49bf2 + sa_data).
# (C:\ root is not writable without elevation - learned on the first attempt.)
set -u
cd /c || exit 1
OUT=Users/Lucky/superagent_migration_ed49bf2.zip
# NOTE: superseded by build_py.py (canonical). If used, pin bsdtar explicitly:
# Git's GNU tar is first on PATH and writes a TAR named .zip (no zip support).
/c/Windows/System32/tar.exe -a -cf "$OUT" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='catboost_info' \
  --exclude='.pytest_cache' --exclude='.pytest_tmp' --exclude='*.egg-info' \
  -T superagent/runs/migration_s61/list.txt
rc=$?
echo "tar exit: $rc"
ls -la "$OUT"
exit $rc