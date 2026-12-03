#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V19
#SBATCH -o single_trait_org_v19.out
#SBATCH -e single_trait_org_v19.err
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

python3 single_trait_scorer_v19/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_scorer_v19/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --max_sentences 48 \
  --essay_model_name microsoft/deberta-v3-base \
  --rubric_model_name microsoft/deberta-v3-base \
  --rubric_lr 1e-4 \
  --rubric_lora_r 8 \
  --rubric_lora_alpha 16 \
  --rubric_lora_dropout 0.1 \
  --rubric_lora_target_modules query_proj,key_proj,value_proj \
  --score_rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --alignment_hidden 512 \
  --pooling_type mean \
  --lr 2e-5 \
  --cross_attn_lr 1e-4 \
  --alignment_lr 1e-4 \
  --loss_type mse \
  --regression_weight 1.0 \
  --dev_ratio 0.1 \
  --save_split_files \
  --run_zero_shot_eval

  #variation of v10 with removed MIL, evidence rubric combination.
