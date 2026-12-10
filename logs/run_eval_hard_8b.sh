#!/usr/bin/env bash
set -e
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export PYTHONPATH=src TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
for name in 8b_sft_r4 8b_sft_r16 8b_sft_r64 8b_sft_r16_all; do
  echo "[$(date "+%F %T")] 开始评测：$name"
  ../envs/project1/bin/python -u scripts/07_evaluate.py --backend hf --model ../models/Qwen3-8B --adapter outputs/$name \
    --load_4bit --test_file data/test/test_hard.jsonl --batch_size 8 --max_new_tokens 256 --exp_name hard_$name \
    > logs/eval_hard_$name.log 2>&1
  echo "[$(date "+%F %T")] 完成评测：$name"
done
echo "[$(date "+%F %T")] 全部完成"
