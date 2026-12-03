#!/bin/bash
#SBATCH --job-name=PATHWAY_TEST_P2
#SBATCH -o pathway_test_p2.out
#SBATCH -e pathway_test_p2.err
#SBATCH --partition=gpu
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

python3 prelim_ca_r30/investi_script.py \
  --adaptor_dir prelim_ca_r30 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_ca_prelim \
  --adapted_root ca_prelim_r30/run_30_crossed \
  --output_root ca_prelim_r30/pathway_intervention_test \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --base_checkpoint_template "{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --base_ckpt_prefix base_prompt \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name roberta-base \
  --rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --cross_attn_direction auto \
  --fusion_init 0.1 \
  --pooling_type auto \
  --head_attn_heads 8 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value,key \
  --conditions full,remove_essay,essay_only \
  --models base,adapted

#this script use already adapted models unders different conditions: original test scenariousing full model, when pooled essay represntation are removed (rubric context + trait embedding), when only pooled essay represntations are used (no rubric context or trait embedding)