#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAGNOSE_V13
#SBATCH --output=single_trait_org_diagnose_v13.out
#SBATCH --error=single_trait_org_diagnose_v13.err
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
echo "SLURM job=$SLURM_JOB_ID node=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

python3 single_trait_scorer_v13/diagnose.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v13 \
  --adapt_root outputs_lora_single_trait_v13/lora_adaptation \
  --output_dir outputs_lora_single_trait_v13/diagnose \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --trait organization \
  --base_seeds 12,22,32,42,52 \
  --split_seeds 12,22,32,42,52 \
  --adaptation_seed 1001 \
  --repeat_adaptation_seed 2001 \
  --ks 0,8,64 \
  --run_ids all \
  --batch_size 1 \
  --pair_microbatch 1 \
  --intervention_essays 80 \
  --temps 0.25,0.5,1,2,4 \
  --device cuda \
  --gpu_dtype float16 \
  --skip_existing
