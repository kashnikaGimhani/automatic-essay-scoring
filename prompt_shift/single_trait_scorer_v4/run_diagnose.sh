#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAG_V4
#SBATCH -o single_trait_org_diag_v4.out
#SBATCH -e single_trait_org_diag_v4.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 single_trait_scorer_v4/diagnose.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --base_root outputs_single_trait_v4 \
  --adapt_root outputs_single_trait_lora_v4/run_30_crossed \
  --split_root target_splits_v3 \
  --output_dir outputs_single_trait_v4/diagnostics \
  --heldout_prompt 2 \
  --trait organization \
  --base_seeds 12,22,32,42,52 \
  --fewshot_sizes 0,8,64 \
  --batch_size 2 \
  --rubric_swap \
  --strict
