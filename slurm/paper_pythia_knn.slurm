#!/bin/bash
#SBATCH --job-name=paper-pythia-knn
#SBATCH --account=bcyi-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4g
#SBATCH --time=00:05:00
#SBATCH --output=/work/hdd/bcyi/eergun/silo-knn/logs/%x-%j.out
#
# The paper's Pythia-1.4B + kNN-LM perplexities, read out of its datastore-scaling figures
# (scripts/paper_pythia_knn.py), into results/paper_pythia_knn.json for ensemble/report.py.
# CPU-only; on the GPU partition because the CPU queue is slow.
#
#   sbatch slurm/paper_pythia_knn.slurm
set -eo pipefail

REPO=/work/nvme/bcyi/eergun/silo-lm
module load pytorch-conda
cd "$REPO"
python3 scripts/paper_pythia_knn.py --figs paper/src/figs --out results/paper_pythia_knn.json
