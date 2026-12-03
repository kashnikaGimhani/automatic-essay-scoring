#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_V12_E123
#SBATCH -o lora_single_trait_v12_E123.out
#SBATCH -e lora_single_trait_v12_E123.err
#SBATCH --partition=bigmem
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
# Run with: sbatch --export=ALL,EXPERIMENT=E1 run_lora_adaptor_E123.sh
# Options: E0 (original), E1, E2, E3, E123 (all combined).
EXPERIMENT=${EXPERIMENT:-E1}
python3 single_trait_scorer_v12/lora_adaptor_E123.py \
  --experiment "$EXPERIMENT" \
  --preserve_weight 0.1 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v12 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template "{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint" \
  --strict_seed_match \
  --output_root "outputs_lora_single_trait_v12/lora_adaptation_${EXPERIMENT}" \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompts 2 \
  --trait organization \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template dev_{k}.tsv \
  --loss_type mse \
  --regression_weight 1.0 \
  --ce_weight 0.2 \
  --num_epochs 30 \
  --lr 5e-4 \
  --cross_attn_lr 2e-4 \
  --alignment_lr 5e-4 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --mil_max_sentences 48 \
  --max_length 480 \
  --rubric_max_length 256 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --sep $'\t'
