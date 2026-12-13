#!/bin/bash
# Run one guarded experiment: scripts/run_exp.sh <run_dir> <train args...>
# Restarts after a guard yield (exit 75) with a 3-min cooldown; stops when STOP exists or training ends.
cd "$(dirname "$0")/.."
run=$1; shift
mkdir -p "$run"
while [ ! -f STOP ]; do
  GUARD_MODE=alongside nice -n 19 .venv/bin/python scripts/train_teacher.py --run "$run" "$@" >> "$run/out.log" 2>&1
  rc=$?
  [ $rc -ne 75 ] && echo "$(date '+%F %T') exited rc=$rc" >> "$run/out.log" && break
  echo "$(date '+%F %T') yielded, cooling down" >> "$run/out.log"; sleep 180
done
