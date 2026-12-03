#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V37
#SBATCH -o single_trait_org_v37.out
#SBATCH -e single_trait_org_v37.err
#SBATCH --partition=bigmem
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
set -x
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Install base_aes_v37.py as single_trait_scorer_v37/base_aes.py
# in the same parent directory as utils.py. No evidence annotation data are used.
python3 single_trait_scorer_v37/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v10.json \
  --output_dir outputs_single_trait_v37/base_prompt8 \
  --heldout_prompt 8 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --sep $'\t' \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 1 \
  --eval_batch_size 1 \
  --grad_accum_steps 4 \
  --num_workers 0 \
  --max_length 512 \
  --max_windows 0 \
  --essay_model_name microsoft/deberta-v3-base \
  --lr 2e-5 \
  --alignment_lr 1e-4 \
  --sentence_heads 8 \
  --sentence_layers 1 \
  --sentence_ffn 1536 \
  --dev_ratio 0.1 \
  --save_split_files \
  --score_scaling trates_direct \
  --run_zero_shot_eval

#baseline model removing evidence based parts from V27/V26
# E4: direct TRATES scaling with unrestricted linear output.
