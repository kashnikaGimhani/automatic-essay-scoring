#!/bin/bash
#SBATCH --job-name=TEST_WRONG_RUBRIC_V3_P2
#SBATCH -o test_wrong_rubric_v3_p2.out
#SBATCH -e test_wrong_rubric_v3_p2.err
#SBATCH --partition=bigmem
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
set -x
trap 'echo "Error at line $LINENO"; exit 1' ERR

module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# TEST ONLY:
# - loads the already trained/adapted checkpoints
# - uses the WRONG rubric JSON only when building the test dataset
# - performs no training and no LoRA adaptation
#
# IMPORTANT:
# Change --wrong_prompt_meta_json to your actual wrong-rubric metadata file.
# Keep --source_adapted_root pointing to the ORIGINAL trained run directory.
# Use a DIFFERENT --output_root so the original correct-rubric results are preserved.

python3 rubric_scorer/test_wrong_v3.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_rubric_level \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template "{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --strict_seed_match \
  --source_adapted_root rubric_level_r30/run_30_crossed \
  --output_root rubric_v1_wrong_v3/test_wrong_rubric_only \
  --qwk_results_dirname qwk_results_2 \
  --wrong_prompt_meta_json ../data/asap_meta_descrip_only.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --loss_type mse \
  --regression_weight 1.0 \
  --ce_weight 1.0 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value,key \
  --sep $'\t'
