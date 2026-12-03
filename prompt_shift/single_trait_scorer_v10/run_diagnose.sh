#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAGNOSE_V10
#SBATCH -o single_trait_org_diagnose_v10.out
#SBATCH -e single_trait_org_diagnose_v10.err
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

# Run from AES_Baseline/prompt_shift. Keep diagnose.py beside base_aes.py and lora_adaptor.py.
python3 single_trait_scorer_v10/diagnose.py \
  --base_root outputs_single_trait_v10 \
  --adapt_root outputs_single_trait_lora_v10/run_30_crossed \
  --split_root target_splits_v3 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --out_dir outputs_single_trait_v10/diagnostics_0_8_64 \
  --heldout_prompt 2 \
  --trait organization \
  --base_seeds 12,22,32,42,52 \
  --fewshot_sizes 0,8,64 \
  --run_ids all \
  --batch_size 4 \
  --ablations all \
  --skip_existing
