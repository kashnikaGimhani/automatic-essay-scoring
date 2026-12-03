#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_V9
#SBATCH -o single_trait_org_v9.out
#SBATCH -e single_trait_org_v9.err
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



python3 single_trait_scorer_v9/base_aes.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --output_dir outputs_single_trait_v9/base_prompt2 \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --trait organization \
  --seeds 12,22,32,42,52 \
  --num_epochs 10 \
  --patience 3 \
  --batch_size 4 \
  --eval_batch_size 8 \
  --max_length 480 \
  --essay_model_name microsoft/deberta-v3-base \
  --lr 2e-5 \
  --head_lr 1e-4 \
  --dev_ratio 0.1 \
  --loss_type mse \
  --save_split_files \
  --run_zero_shot_eval

  #target on training and testing only on one trait of the target prompt. 
  # Essay-only E1 baseline with DeBERTa-v3-base encoder; architecture unchanged.
