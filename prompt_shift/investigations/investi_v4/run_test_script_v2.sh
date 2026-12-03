#!/bin/bash
#SBATCH --job-name=WRONG_RUBRIC_TEST_V2
#SBATCH -o wrong_rubric_test_v2.out
#SBATCH -e wrong_rubric_test_v2.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 investigations/investi_v3/test_script.py \
  --adaptor_dir investigations/investi_v3 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_investi_v3 \
  --adapted_root investigations/v3 \
  --output_root investigations/v3_wrong_rubric_test_v2 \
  --wrong_prompt_meta_json investigations/investi_v3/asap_prompt_meta_v8.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name roberta-base \
  --rubric_text_field cross_attention_score_texts \
  --score_rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --cross_attn_direction auto \
  --pooling_type auto \
  --head_attn_heads 8 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value,key \
  --sep $'\t'

#test the model using wrong rubrics switched across different traits