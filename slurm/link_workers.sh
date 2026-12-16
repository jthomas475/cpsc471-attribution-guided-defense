#!/bin/bash
# Symlink every worker output shard (teammates and own worker jobs) into the main run so the
# analysis and later stages see them. Safe to rerun.
RUN=${RUN:-/nfs/roberts/scratch/cpsc4710/cpsc4710_tzc2/results/main}
for u in cpsc4710_tzc2 cpsc4710_jt2332 cpsc4710_tkl26; do
  d=/nfs/roberts/scratch/cpsc4710/$u/agd_out
  [ -d "$d" ] || continue
  for f in "$d"/*.jsonl; do [ -e "$f" ] && ln -sfn "$f" "$RUN/$(basename "$f")"; done
done
ls -l "$RUN" | grep -c " -> "
