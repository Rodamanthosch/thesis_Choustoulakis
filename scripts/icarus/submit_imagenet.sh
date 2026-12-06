#!/bin/bash
# =============================================================================
# submit_imagenet.sh -- submit an ImageNet-256 run on Icarus as a chain of Slurm jobs.
#
#   GPUS=<per node> TIME=<wall time> bash scripts/icarus/submit_imagenet.sh <model> [N_JOBS] [EPOCHS]
#
#   GPUS=1 TIME=24:00:00 bash scripts/icarus/submit_imagenet.sh spatial-nogate-b16-offset-class 8 250
#
# Sets the Icarus defaults and hands over to scripts/aris/submit_imagenet.sh, which
# queues N_JOBS (default 1) jobs of scripts/aris/train_imagenet.sbatch: each starts
# after the previous one ends (afterany) and resumes from $OUT/checkpoint-last.pt.
# EPOCHS defaults to 100 and overrides the config's. The models are listed there.
# Cancel the rest of a chain with:  scancel -n jim-imagenet-<model>
#
# Knobs (environment variables):
#   GPUS       GPUs per node (required)      sinfo -p gh200 -o "%P %G %l %D"
#   TIME       wall time per job (required)  the same command: %G = GPUs, %l = time limit
#              (jobs are --exclusive: set GPUS to all the GPUs of a node)
#   ACCOUNT    default alloc-pr-2026-10-17
#   PARTITION  default gh200
#   JIM_ROOT   default /nfs/scratch/alloc-pr-2026-10-17/n.spanos/jim (scripts/icarus/setup_env.sh);
#              logs in $JIM_ROOT/logs
#   NODES, ACCUM, DATA_DIR, OUT   as in scripts/aris/submit_imagenet.sh
#              (OUT default $JIM_ROOT/runs/imagenet/<model>)
#
# Smoke test (1 epoch on the 50k val images, separate output folder):
#   source /nfs/scratch/alloc-pr-2026-10-17/n.spanos/jim/env.sh      # sets DATA, RUNS
#   GPUS=1 TIME=01:00:00 DATA_DIR=$DATA/imagenet_quick \
#     OUT=$RUNS/imagenet/spatial-nogate-b16-offset-class-smoke \
#     bash scripts/icarus/submit_imagenet.sh spatial-nogate-b16-offset-class 1 1
# =============================================================================
set -euo pipefail

export GPUS=${GPUS:?set GPUS, the GPUs per node (sinfo -p gh200 -o \"%P %G %l %D\")}
export TIME=${TIME:?set TIME, the wall time per job, within the partition limit (sinfo -p gh200 -o \"%P %G %l %D\")}
export ACCOUNT=${ACCOUNT:-alloc-pr-2026-10-17}
export PARTITION=${PARTITION:-gh200}
export JIM_ROOT=${JIM_ROOT:-/nfs/scratch/alloc-pr-2026-10-17/n.spanos/jim}

HERE=$(cd "$(dirname "$0")" && pwd)
exec bash "$HERE/../aris/submit_imagenet.sh" "$@"
