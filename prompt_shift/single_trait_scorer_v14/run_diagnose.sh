#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAGNOSE_V14
#SBATCH -o single_trait_org_diagnose_v14.out
#SBATCH -e single_trait_org_diagnose_v14.err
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

# Execute from your project root; place diagnose_v14.py next to base_aes.py and lora_adaptor.py.
# Fixed heldout test.tsv only; absolutely no training/adaptation.
python3 single_trait_scorer_v14/diagnose.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v14 \
  --adapted_root outputs_single_trait_v14_lora/run_30_crossed \
  --output_dir outputs_single_trait_v14/diagnostics \
  --heldout_prompt 2 \
  --trait organization \
  --shots 0,8,64 \
  --base_seeds 12,22,32,42,52 \
  --split_seeds 12,22,32,42,52 \
  --run_ids all \
  --adaptation_seed 1001 \
  --repeat_adaptation_seed 2001 \
  --batch_size 4 \
  --skip_existing
