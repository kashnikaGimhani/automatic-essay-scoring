#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAGNOSE_V5
#SBATCH -o single_trait_org_diagnose_v5.out
#SBATCH -e single_trait_org_diagnose_v5.err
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

python3 single_trait_scorer_v5/diagnose.py \
 --data_path ../data/asap_train_with_all_traits.tsv \
 --prompt_meta_json ../data/asap_prompt_meta_v4.json \
 --base_root outputs_single_trait_v5 \
 --adapted_root outputs_single_trait_lora_v5/run_30_crossed \
 --output_dir outputs_single_trait_v5/diagnostics \
 --heldout_prompt 2 \
 --trait organization \
 --seeds 12,22,32,42,52 \
 --fewshot_sizes 8,64 \
 --eval_batch_size 2 \
 --token_top_k 12
