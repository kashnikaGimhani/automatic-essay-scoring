#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_V15_GPU
#SBATCH -o single_trait_v15_gpu.out
#SBATCH -e single_trait_v15_gpu.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -eo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1


python3 single_trait_scorer_v15/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_v15_gpu/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 1 \
  --max_length 512 \
  --essay_token_budget 370 \
  --rubric_token_budget 128 \
  --essay_model_name microsoft/deberta-v3-base \
  --score_rubric_text_field cross_attention_score_texts \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --cross_level_heads 4 \
  --cross_level_ffn_hidden 256 \
  --matching_hidden 256 \
  --position_scale 0.1 \
  --residual_scale 0.1 \
  --regression_weight 1.0 \
  --ce_weight 1.0 \
  --ranking_weight 0.25 \
  --ranking_margin 0.5 \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

#v13 extension with cross level attention, new loss function, and new rubric file with P7,P8 ranges changed.