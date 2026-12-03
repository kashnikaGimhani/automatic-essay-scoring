#!/bin/bash
#SBATCH --job-name=LORA_SINGLE_TRAIT_V18
#SBATCH -o lora_single_trait_v18.out
#SBATCH -e lora_single_trait_v18.err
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

# Put lora_adaptor_v18.py as single_trait_scorer_v18/lora_adaptor.py
# beside the V18 base_aes.py (joint self-attention gold-conditioned prototype model).
# 30 crossed runs, 8/64-shot, test fixed across split seeds.
# GPU-friendly microbatch=1, accumulation=4 preserves effective batch=4.
# Full D1-D16 test-time diagnostics. See diagnostics_v18_full.py beside lora_adaptor.py.
python3 single_trait_scorer_v18/lora_adaptor.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v18 \
  --base_ckpt_prefix base_prompt \
  --base_checkpoint_template '{base_ckpt_prefix}{heldout_prompt}/seed_{seed}/best_checkpoint' \
  --strict_seed_match \
  --output_root outputs_single_trait_v18_lora/run_30_crossed \
  --qwk_results_dirname qwk_results_2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompts 2 \
  --trait organization \
  --fewshot_sizes 8,64 \
  --base_seeds 12,22,32,42,52 \
  --seeds 12,22,32,42,52 \
  --seed 1001 \
  --repeat_adaptation_seed 2001 \
  --dev_file_template 'dev_{k}.tsv' \
  --loss_type mse \
  --regression_weight 1.0 \
  --num_epochs 30 \
  --patience 5 \
  --lr 5e-4 \
  --alignment_lr 5e-4 \
  --batch_size 1 \
  --eval_batch_size 2 \
  --grad_accum_steps 4 \
  --num_workers 2 \
  --score_rubric_text_field cross_attention_score_texts \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,key_proj,value_proj \
  --sep $'\t' \
  --run_diagnostics \
  --diagnostic_shots 0,8,64 \
  --diagnostic_top_drop_fraction 0.2 \
  --diagnostic_temperatures 0.05,0.2,0.5,1.0
