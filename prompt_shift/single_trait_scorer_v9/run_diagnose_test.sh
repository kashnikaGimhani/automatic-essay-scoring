#!/bin/bash
#SBATCH --job-name=SINGLE_TRAIT_ORG_DIAG_V9
#SBATCH -o single_trait_org_diag_v9.out
#SBATCH -e single_trait_org_diag_v9.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=sarathka@staff.vuw.ac.nz
set -euo pipefail
module load GCCcore/11.2.0
module load Python/3.9.6
source mytest/bin/activate
export PYTHONUNBUFFERED=1

# Run from the same working directory used in your original run_lora_adaptor_2.sh.
# Place diagnose_e1_test_only.py inside single_trait_scorer_v9/ beside base_aes.py/lora_adaptor.py/protocol.py.
python3 single_trait_scorer_v9/diagnose_test.py \
  --data_path ../data/asap_train_with_all_traits.tsv \
  --split_root target_splits_v3 \
  --base_root outputs_single_trait_v9 \
  --adapt_root outputs_single_trait_lora_v9/run_30_crossed \
  --output_dir outputs_single_trait_lora_v9/diagnostics \
  --prompt_meta_json ../data/asap_prompt_meta_v4.json \
  --trait organization \
  --heldout_prompt 2 \
  --fewshot_sizes 8,64 \
  --max_length 480 \
  --eval_batch_size 8 \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.1 \
  --lora_target_modules query_proj,value_proj,key_proj \
  --save_embeddings
