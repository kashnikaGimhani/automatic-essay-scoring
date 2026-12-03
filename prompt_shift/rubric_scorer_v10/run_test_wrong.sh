#!/bin/bash
#SBATCH --job-name=TEST_SWITCHED_RUBRICS
#SBATCH -o test_switched_rubrics.out
#SBATCH -e test_switched_rubrics.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
set -euo pipefail
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 rubric_scorer_v10/test_wrong.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_rubric_scorer_v10 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template '{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --source_adapted_root rubric_scorer_v10_r30/run_30_crossed \
  --output_root rubric_scorer_v10_r30/switched_rubric_tests \
  --correct_prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --switched_trait_json ../data/asap_meta_switched_traits.json \
  --switched_level_json ../data/asap_meta_switched_levels.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 --lora_alpha 16 --lora_dropout 0.1 \
  --lora_target_modules query,value,key \
  --eval_batch_size 8 --max_length 480 --rubric_max_length 256
