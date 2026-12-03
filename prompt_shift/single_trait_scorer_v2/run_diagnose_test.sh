#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAG_V2
#SBATCH -o single_trait_org_diag_v2.out
#SBATCH -e single_trait_org_diag_v2.err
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

# Execute from project prompt_shift root. Ensure diagnose_e2_test_only.py
# is in the same folder as base_aes.py, lora_adaptor.py and protocol.py.
python3 single_trait_scorer_v2/diagnose_test.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v2 \
  --adapt_root outputs_single_trait_lora_v2/run_30_crossed \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --trait organization \
  --fewshot_sizes 8,64 \
  --base_seeds 12,22,32,42,52 \
  --split_seeds 12,22,32,42,52 \
  --primary_adaptation_seed 1001 \
  --repeat_adaptation_seed 2001 \
  --batch_size 4 \
  --output_dir outputs_single_trait_lora_v2/diagnostics \
  --skip_existing

# Optional additions:
# --run_ids 1,2            # Quick test before all 30 runs
# --save_token_evidence   # Also export token attention rankings
