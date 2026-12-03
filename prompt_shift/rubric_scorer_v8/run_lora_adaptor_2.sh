#!/bin/bash
#SBATCH --job-name=LORA_RUBRIC_SCORER_V8
#SBATCH -o lora_rubric_scorer_v8.out
#SBATCH -e lora_rubric_scorer_v8.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
set -x
trap 'echo "Error at line $LINENO"; exit 1' ERR

module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# IMPORTANT: keep lora_rubric_level_adaptor.py and base_rubric_level_scorer.py
# in the same directory because the adaptor imports the shared architecture from it.
python3 rubric_scorer_v8/lora_adaptor.py \
  --similarity_investigation \
  --similarity_output_dirname similarity_results \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_rubric_scorer_v8 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template "{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --strict_seed_match \
  --output_root rubric_scorer_v8_r30/run_30_crossed \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template dev_{k}.tsv \
  --loss_type mse \
  --regression_weight 1.0 \
  --num_epochs 30 \
  --lr 5e-4 \
  --cross_attn_lr 2e-4 \
  --alignment_lr 5e-4 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --mil_max_sentences 48 \
  --semantic_cache_dir semantic_embedding_cache \
  --semantic_batch_size 64 \
  --max_length 480 \
  --rubric_max_length 256 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value,key \
  --sep $'\t'
