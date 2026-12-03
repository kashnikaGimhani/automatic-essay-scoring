#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAG_V3
#SBATCH -o single_trait_org_diag_v3.out
#SBATCH -e single_trait_org_diag_v3.err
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

python3 single_trait_scorer_v3/diagnose.py \
 --project_dir single_trait_scorer_v3 \
 --data_path ../data/asap_train_with_all_traits.tsv \
 --prompt_meta_json ../data/asap_prompt_meta_v4.json \
 --split_root target_splits_v3 \
 --base_root outputs_single_trait_v3 \
 --adapt_root outputs_single_trait_lora_v3/run_30_crossed \
 --heldout_prompt 2 --trait organization \
 --k 8,64 --stage adapted --runs all \
 --batch_size 4 \
 --lora_r 8 --lora_alpha 16 --lora_dropout 0.1 \
 --lora_target_modules query,value,key \
 --output_dir outputs_single_trait_lora_v3/diagnostics
