#!/bin/bash
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
LOGDIR=$ROOT/plans/logs_bfs_middle_2026-06-18
NODES=(gipdeep12 gipdeep9 gipdeep7 gipdeep10 gipdeep11 gipdeep6)
SHAPES=$(ls -d $ROOT/TrainData/TOSCA/mesh_multilevel/*/manifest.json | sed 's#.*/mesh_multilevel/##;s#/manifest.json##')
rm -f $LOGDIR/_ALL_DONE_REVDIST
i=0
for s in $SHAPES; do
  node=${NODES[$((i%${#NODES[@]}))]}
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh._diag_revert_distance $s"
  srun --nodelist=$node --cpus-per-task=2 --mem=16G --time=01:00:00 -J rd_$s bash -lc "$inner" &> $LOGDIR/rd_$s.log &
  i=$((i+1))
done
wait
echo "done $(date)" > $LOGDIR/_ALL_DONE_REVDIST
