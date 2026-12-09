#!/usr/bin/env bash
# Bring-up and tool-choice for each given species or candidate key; one line of each result.
#   bash scripts/screen.sh bolt occ jan-v3
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p data/logs
for k in "$@"; do
  uv run python scripts/phase0_bringup.py species "$k" > "data/logs/bringup-$k.log" 2>&1
  code=$?
  if [ $code -ne 0 ]; then echo "$k: BRING-UP FAILED: $(grep -E 'Error|error' "data/logs/bringup-$k.log" | tail -1 | cut -c1-220)"; continue; fi
  grep "^$k: " "data/logs/bringup-$k.log" | cut -c1-230
  uv run python scripts/tool_choice.py "$k" 2>&1 | grep -E "^$k: " | cut -c1-200
done
