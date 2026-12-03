#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_CON_V7
#SBATCH -o single_trait_org_con.out
#SBATCH -e single_trait_org_con.err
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



python3 single_trait_scorer_v7/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_v7_con/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --trait content \
  --seeds 12,22,32,42,52 \
  --num_epochs 10 \
  --patience 3 \
  --max_length 480 \
  --batch_size 1 \
  --eval_batch_size 2 \
  --grad_accum_steps 4 \
  --lr 2e-5 \
  --head_lr 1e-4 \
  --essay_model_name microsoft/deberta-v3-base \
  --rubric_model_name microsoft/deberta-v3-base \
  --rubric_max_length 256 \
  --score_rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --fusion_lr 1e-4 \
  --no-freeze_rubric_encoder \
  --rubric_lora_r 8 \
  --rubric_lora_alpha 16 \
  --rubric_lora_dropout 0.1 \
  --rubric_lora_target_modules query_proj,value_proj \
  --rubric_lr 1e-5 \
  --match_weight 1.0 \
  --base_weight 0.25 \
  --final_weight 1.0 \
  --prior_sigma 0.18 \
  --adapter_bottleneck 64 \
  --adapter_dropout 0.1 \
  --adapter_scale_init 0.1 \
  --adapter_lr 1e-4 \
  --dev_ratio 0.1 \
  --loss_type mse \
  --save_split_files \
  --run_zero_shot_eval

  # same archi as v6 with encoders changes to deberta-v3-base and unfreeze and added lora adaptor to rubric encoder during base training.
