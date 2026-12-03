#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAGNOSE_V7
#SBATCH -o single_trait_org_diagnose_v7.out
#SBATCH -e single_trait_org_diagnose_v7.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Run from the prompt_shift directory. Place diagnose_v7_v6.py here.
python3 single_trait_scorer_v7/diagnose.py \
 --v7-module single_trait_scorer_v7/base_aes.py \
 --v6-module single_trait_scorer_v6/base_aes.py \
 --v7-root outputs_single_trait_v7 \
 --v6-root outputs_single_trait_v6 \
 --v7-adapt-root outputs_single_trait_lora_v7/run_30_crossed \
 --v6-adapt-root outputs_single_trait_lora_v6/run_30_crossed \
 --data-path ../data/asap_train_with_all_traits.tsv \
 --prompt-meta-json ../data/asap_prompt_meta_v4.json \
 --out-dir outputs_single_trait_v7/diagnostics_v2 \
 --heldout-prompt 2 \
 --trait organization \
 --seeds 12,22,32,42,52 \
 --stages 0,8,64 \
 --batch-size 1 \
 --strict-checkpoints