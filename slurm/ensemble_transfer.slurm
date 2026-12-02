#!/bin/bash
#SBATCH --job-name=ens-transfer
#SBATCH --account=bcyi-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --cpus-per-task=8
#SBATCH --mem=128g
#SBATCH --time=02:00:00
#SBATCH --output=/work/hdd/bcyi/eergun/silo-knn/logs/%x-%A_%a.out
#
# Cross-domain transfer of the trained combiners (ensemble/transfer.py): heads trained on one domain,
# evaluated on another's test with the target's own kNN-LM. Array index -> (target, group), 17 tasks:
#   0-3    light: every arm but nonlinear, all four sources, on target Enron / cc-news / Wikipedia / Github
#   4-15   nonlinear from one source, the 12 off-diagonal (source, target) pairs
#   16     nonlinear Enron -> Enron, a check that the nonlinear path reproduces the in-domain runs
# (the other nonlinear diagonals are the in-domain runs themselves). A task whose JSON exists exits.
#
#   sbatch --array=0-16 slurm/ensemble_transfer.slurm
#   # smoke test: diagonal only, two seeds, written outside transfer/
#   sbatch --array=0 --time=00:45:00 --export=ALL,SMOKE=1 slurm/ensemble_transfer.slurm
set -eo pipefail

REPO=/work/nvme/bcyi/eergun/silo-lm
VENV=/work/hdd/bcyi/eergun/silo-knn/venv
DOMAINS=("Enron_Emails" "cc-news" "Wikipedia_(en)" "Github")
WORKS=("/work/hdd/bcyi/eergun/silo-knn" "/work/nvme/bcyi/eergun/silo-knn-ccnews"
       "/work/hdd/bcyi/eergun/silo-knn-wiki" "/work/hdd/bcyi/eergun/silo-knn-github")

TASKS=()
for t in 0 1 2 3; do TASKS+=("$t light"); done
for t in 0 1 2 3; do for s in 0 1 2 3; do [ $s = $t ] || TASKS+=("$t nonlinear $s"); done; done
TASKS+=("0 nonlinear 0")
set -- ${TASKS[$SLURM_ARRAY_TASK_ID]}
T=$1 GROUP=$2 S=${3:-}
TARGET=${DOMAINS[$T]}
DIR=${WORKS[$T]}/out/pythia-1.4B/ensemble/$TARGET/transfer

if [ "$GROUP" = "light" ]; then
    ARGS=(--batch_size 2048)
    NAME=light
else
    ARGS=(--arms nonlinear --sources "${DOMAINS[$S]}" --batch_size 256)
    NAME=nonlinear_from_${DOMAINS[$S]}
fi
if [ "${SMOKE:-0}" = "1" ]; then
    DIR=${WORKS[$T]}/out/pythia-1.4B/ensemble/$TARGET/transfer_smoke
    [ "$GROUP" = "light" ] && ARGS+=(--sources "$TARGET")
    ARGS+=(--seeds 0 1)
fi
OUT=$DIR/$NAME.json
if [ -f "$OUT" ]; then
    echo "$TARGET: $OUT exists"
    exit 0
fi

module load pytorch-conda
source "$VENV/bin/activate"
export PYTHONPATH=$REPO:$REPO/scripts
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "target $TARGET, group $NAME: ${ARGS[*]}"
t0=$(date +%s)
python3 -m ensemble.transfer --target "$TARGET" "${ARGS[@]}" --out "$OUT"
echo "transfer $TARGET $NAME: $(( $(date +%s) - t0 ))s"
