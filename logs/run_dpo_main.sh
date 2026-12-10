#!/usr/bin/env bash
set -e
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg
PY=../envs/project1/bin/python
M=../models/Qwen3-8B
EXP=8b_dpo_main
if [[ -e outputs/$EXP ]]; then echo "outputs/$EXP 已存在，停止"; exit 1; fi
echo "[$(date "+%F %T")] 开始训练：$EXP"
$PY -u scripts/06_train_dpo.py --qlora --model_name_or_path $M --sft_adapter outputs/8b_sft_r16_all \
  --train_file data/dpo_hard/train.jsonl --val_file data/dpo_hard/val.jsonl \
  --beta 0.1 --rpo_alpha 0.5 --lr 5e-6 --epochs 2 --batch_size 1 --grad_accum 16 --seed 42 \
  --exp_name $EXP > logs/$EXP.log 2>&1
echo "[$(date "+%F %T")] 训练完成：$EXP"
EV="--backend hf --model $M --load_4bit --batch_size 8 --max_new_tokens 256"
$PY -u scripts/07_evaluate.py $EV --adapter outputs/$EXP --test_file data/test/test_hard.jsonl --exp_name hard_$EXP > logs/eval_hard_$EXP.log 2>&1
echo "[$(date "+%F %T")] 完成评测：hard_$EXP"
$PY -u scripts/07_evaluate.py $EV --adapter outputs/$EXP --test_file data/test/test.jsonl --exp_name $EXP > logs/eval_$EXP.log 2>&1
echo "[$(date "+%F %T")] 完成评测：$EXP"
# SFT 基座在原测试集上用同样的 batch=8 再评一次，保证 DPO 前后对比口径一致
$PY -u scripts/07_evaluate.py $EV --adapter outputs/8b_sft_r16_all --test_file data/test/test.jsonl --exp_name 8b_sft_r16_all_bs8 > logs/eval_8b_sft_r16_all_bs8.log 2>&1
echo "[$(date "+%F %T")] 完成评测：8b_sft_r16_all_bs8"
echo "[$(date "+%F %T")] 全部完成"
