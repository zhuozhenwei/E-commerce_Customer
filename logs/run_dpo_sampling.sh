#!/usr/bin/env bash
set -e
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0
echo "[$(date "+%F %T")] 开始采样"
../envs/project1/bin/python -u scripts/04_gen_candidates.py --backend vllm --model ../models/Qwen3-8B \
  --adapter outputs/8b_sft_r16_all --inp data/dpo_hard/prompts.jsonl --out data/dpo_hard/candidates.jsonl \
  --n_queries 100000 --n 4 --temperature 0.9 --top_p 0.95 \
  --max_lora_rank 16 --enforce_eager --max_model_len 2048 --gpu_memory_utilization 0.92
echo "[$(date "+%F %T")] 采样完成"
