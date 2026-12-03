#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_ORG_V2
#SBATCH -o lora_single_trait_org_v2.out
#SBATCH -e lora_single_trait_org_v2.err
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

python3 single_trait_scorer_v2/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v2 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template '{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --strict_seed_match \
  --output_root outputs_single_trait_lora_v2/run_30_crossed \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --trait organization \
  --heldout_prompts 2 \
  --fewshot_sizes 8,16,32,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template 'dev_{k}.tsv' \
  --loss_type mse \
  --num_epochs 30 \
  --patience 5 \
  --lr 5e-4 \
  --head_lr 5e-4 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query,value,key
