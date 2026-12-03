#!/bin/bash
#SBATCH --job-name=BASE_INVESTI_v2_4
#SBATCH -o base_investi_v2_4.out
#SBATCH -e base_investi_v2_4.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=10:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz

set -euo pipefail
set -x

trap 'echo "Error at line $LINENO"; exit 1' ERR

module load GCCcore/11.2.0
module load Python/3.9.6

source mytest/bin/activate
export PYTHONUNBUFFERED=1

python3 investigations/investi_v2/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_investi_v2/base_prompt4 \
  --prompt_meta_json investigations/investi_v2/asap_prompt_meta_v8.json \
  --heldout_prompt 4 \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --rubric_max_length 256 \
  --rubric_model_name roberta-base \
  --rubric_text_field cross_attention_score_texts \
  --cross_attn_heads 8 \
  --fusion_init 0.1 \
  --pooling_type attention \
  --cross_attn_direction rubric_to_essay \
  --head_attn_heads 8 \
  --lr 2e-5 \
  --cross_attn_lr 1e-4 \
  --regressor_lr 1e-4 \
  --dev_ratio 0.1 \
  --save_split_files


# Same cross-attention architecture. Base training now runs seed-wise and saves seed_<seed>/best_checkpoint folders. Essay encoder uses only Prompt ID + prompt description.
#  --head_rubric_attention \
