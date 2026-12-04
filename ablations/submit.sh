#!/bin/bash
# Submit ablation runs to the Vanda queue. Run from the login node, inside your bn3406 folder.
#   bash submit.sh                  -> all eight runs
#   bash submit.sh t2_only ssim     -> only the named runs
#   bash submit.sh compare          -> the results tables (after runs finish)
cd "$(dirname "$0")" && mkdir -p logs
names="$@"
[ -z "$names" ] && names="baseline_vanda seed43 t2_only ssim augment drop_t1c drop_t1n drop_t2w"
for name in $names; do
    cmd=train; [ "$name" = compare ] && cmd=compare
    qsub -N "$name" -o "logs/pbs_$name.txt" -v "CMD=$cmd,NAME=$name" job.pbs
done
echo "Check the queue:  qstat        Watch a run:  tail -f logs/NAME.log"
