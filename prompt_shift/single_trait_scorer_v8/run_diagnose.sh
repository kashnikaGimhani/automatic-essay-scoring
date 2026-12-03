#!/bin/bash
#SBATCH --job-name=DIAG_V8_V3_ALLSHOTS
#SBATCH -o single_trait_org_diagnose_v8.out
#SBATCH -e single_trait_org_diagnose_v8.err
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

# Put diagnose_v8_test_only.py beside the V8 base_aes.py and protocol.py.
# This job evaluates existing weights ONLY. It does not train/adapt.
python3 single_trait_scorer_v8/diagnose.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v8 \
  --adapt_root outputs_single_trait_lora_v8/run_30_crossed \
  --v3_base_root outputs_single_trait_v3 \
  --v3_base_py single_trait_scorer_v3/base_aes.py \
  --v3_adapt_root outputs_single_trait_lora_v3/run_30_crossed \
  --v3_adapt_checkpoint best_e1_trainable.pt \
  --heldout_prompt 2 \
  --trait organization \
  --ks 0,8,64 \
  --base_seeds 12,22,32,42,52 \
  --split_seeds 12,22,32,42,52 \
  --batch_size 4 \
  --max_pair_essays 200 \
  --output_dir outputs_diagnose_v8_v3_allshots \
  --skip_missing

# IMPORTANT: Adjust --v3_adapt_root and --v3_adapt_checkpoint to match your V3 outputs.
# Quick smoke test: append --run_ids 1 --max_essays 20 above before running all 30.
