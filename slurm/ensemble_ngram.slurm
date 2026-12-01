#!/bin/bash
#SBATCH --job-name=ens-ngram
#SBATCH --account=bcyi-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --cpus-per-task=4
#SBATCH --mem=64g
#SBATCH --time=01:00:00
#SBATCH --output=/work/hdd/bcyi/eergun/silo-knn/logs/%x-%A_%a.out
#
# He et al.'s n-gram frequency / fertility features (ensemble/ngram_features.py) for one domain per array
# task, after slurm/ensemble_prep.slurm; ensemble/train.py --arm he needs them. CPU-only (numpy sorts over
# the datastore's tokens); on the GPU partition because the CPU queue is slow.
#
#   sbatch --array=0-3 slurm/ensemble_ngram.slurm
set -eo pipefail

REPO=/work/nvme/bcyi/eergun/silo-lm
VENV=/work/hdd/bcyi/eergun/silo-knn/venv
SPECS=("Enron_Emails /work/hdd/bcyi/eergun/silo-knn 8" "cc-news /work/nvme/bcyi/eergun/silo-knn-ccnews 9"
       "Wikipedia_(en) /work/hdd/bcyi/eergun/silo-knn-wiki 31" "Github /work/hdd/bcyi/eergun/silo-knn-github 39")
set -- ${SPECS[$SLURM_ARRAY_TASK_ID]}

module load pytorch-conda
source "$VENV/bin/activate"
export PYTHONPATH=$REPO:$REPO/scripts
t0=$(date +%s)
python3 -m ensemble.ngram_features --work "$2" --subset "$1" --last_idx $3
echo "ngram $1: $(( $(date +%s) - t0 ))s"
