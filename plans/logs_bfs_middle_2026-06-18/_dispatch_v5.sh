#!/bin/bash
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
LOGDIR=$ROOT/plans/logs_bfs_middle_2026-06-18
NODES=(gipdeep12 gipdeep9 gipdeep7 gipdeep10 gipdeep11 gipdeep6)
SHAPES=$(ls -d $ROOT/TrainData/TOSCA/mesh_multilevel/*/manifest.json | sed 's#.*/mesh_multilevel/##;s#/manifest.json##')
rm -f $LOGDIR/_ALL_DONE_V5
i=0
for s in $SHAPES; do
  node=${NODES[$((i%${#NODES[@]}))]}
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh._rebuild_onL0 $s --save"
  srun --nodelist=$node --cpus-per-task=2 --mem=16G --time=03:00:00 -J v5_$s bash -lc "$inner" &> $LOGDIR/v5_$s.log &
  i=$((i+1))
done
wait
echo "done $(date)" > $LOGDIR/_ALL_DONE_V5
