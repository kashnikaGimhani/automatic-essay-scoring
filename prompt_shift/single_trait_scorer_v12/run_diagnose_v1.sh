#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_V12_DIAGNOSTICS
#SBATCH -o single_trait_v12_diagnostics.out
#SBATCH -e single_trait_v12_diagnostics.err
#SBATCH --partition=bigmem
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

# Put diagnose_method2_d1_d5.py, base_aes.py, and lora_adaptor.py together.
# Run from the same working directory as your original adaptation job.
python3 single_trait_scorer_v12/diagnose_v1.py \
  --base_root outputs_single_trait_v12 \
  --adapt_root outputs_lora_single_trait_v12/lora_adaptation \
  --split_root target_splits_v3 \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --heldout_prompt 2 \
  --trait organization \
  --fewshot_sizes 8,16,32,64 \
  --stages both \
  --mil_strengths 1.0,0.0 \
  --batch_size 4 \
  --max_evidence_essays 30 \
  --output_dir outputs_single_trait_v12_diagnostics \