#!/bin/bash
# Example SLURM job for HSFM. Copy and edit partition/account paths for your cluster.
#
#   sbatch scripts/slurm/HSFM.example.slurm
#   sbatch scripts/slurm/HSFM.example.slurm -- --refresh_val_cache --refresh_test_cache

#SBATCH --job-name=hsfm
#SBATCH --nodes=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail

HSFM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${HSFM_ROOT}"

mkdir -p cache/torch cache/huggingface cache/xdg logs/slurm outputs

# Uncomment and adjust for your environment:
# module load Python/3.9
# source .venv/bin/activate

bash scripts/run_waterbirds.sh "$@"
