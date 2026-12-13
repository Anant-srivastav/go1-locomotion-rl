#!/bin/bash
# Stop all locomotion training immediately and keep it stopped (training saves a checkpoint first).
# Resume later with:  rm STOP  and start the supervisor again.
cd "$(dirname "$0")/.."
touch STOP
for f in train.pid supervisor.pid; do
  [ -f "$f" ] && kill -TERM "$(cat "$f")" 2>/dev/null && echo "sent stop to $f ($(cat "$f"))"
done
echo "Stopped. (remove the STOP file to allow training again)"
