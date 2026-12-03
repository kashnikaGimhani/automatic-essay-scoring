#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V21_DIAG_V2
#SBATCH -o single_trait_org_v21_diag_v2.out
#SBATCH -e single_trait_org_v21_diag_v2.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Test-only: uses EXISTING trained base and LoRA checkpoints; no training steps.
# Put diagnostics_d1_d2_pooling.py alongside V21 base_aes.py, lora_adaptor.py, diagnostics.py.
python3 single_trait_scorer_v21/diagnostics_v2.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v21 \
  --adapt_root outputs_single_trait_v21_lora/run_30_crossed \
  --output_root outputs_single_trait_v21_diagnostics_v2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompts 2 \
  --trait organization \
  --shots 0,8,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --score_rubric_text_field cross_attention_score_texts \
  --batch_size 2 \
  --num_workers 1 \
  --zero_reference_per_level 32 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --strict_seed_match \
  --skip_existing
