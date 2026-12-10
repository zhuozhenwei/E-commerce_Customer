#!/usr/bin/env bash
# v4（12-07）：与 v3 只差一处 —— 去掉 anti_refusal 对（05c --no_antirefusal，偏好对 data/dpo_hard/*_v4.jsonl）。
# 原因：v3 的 448 对 anti_refusal 以 UNSURE_ANSWERS 三句拒答话术为 rejected，而 SFT aug 在 oos 上说的正是这三句
#      （oos chosen 只有 40 对），导致 oos 71.2 -> 48.8；unseen 用另一套话术，反而 93.8 -> 97.5。
#      SFT aug 本身无过度拒答（480 道非 oos 题零误拒），anti_refusal 已不需要。
# 采样复用 candidates_v3.jsonl；DPO 超参与 v1/v2/v3 完全一致
set -euo pipefail
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src
PY=../envs/project1/bin/python
M=../models/Qwen3-8B
SFT=8b_sft_r16_all_aug
EXP=8b_dpo_v4
EV="--backend hf --model $M --load_4bit --batch_size 8 --max_new_tokens 256"
log() { echo "[$(date '+%F %T')] $*"; }

[[ -s data/dpo_hard/train_v4.jsonl ]] || $PY scripts/05c_build_pref_pairs.py --inp data/dpo_hard/candidates_v3.jsonl \
  --prompts data/dpo_hard/prompts_v3.jsonl --no_antirefusal --tag v4 > logs/05c_v4.log 2>&1
log "偏好对：$(python3 -c 'import json;s=json.load(open("data/dpo_hard/pref_stats_v4.json"));print(s["pairs"],s["pair_type"])')"

if [[ -s outputs/$EXP/adapter_model.safetensors ]]; then log "跳过已完成：$EXP"; else
  [[ -e outputs/$EXP ]] && { log "outputs/$EXP 不完整，停止"; exit 1; }
  log "开始训练：$EXP"
  $PY -u scripts/06_train_dpo.py --qlora --model_name_or_path $M --sft_adapter outputs/$SFT \
    --train_file data/dpo_hard/train_v4.jsonl --val_file data/dpo_hard/val_v4.jsonl \
    --beta 0.1 --rpo_alpha 0.5 --lr 5e-6 --epochs 2 --batch_size 1 --grad_accum 16 --seed 42 \
    --exp_name $EXP > logs/$EXP.log 2>&1
  log "训练完成：$EXP"
fi
$PY -u scripts/07_evaluate.py $EV --adapter outputs/$EXP --test_file data/test/test_hard.jsonl --exp_name hard_$EXP > logs/eval_hard_$EXP.log 2>&1
log "完成评测：hard_$EXP"
$PY -u scripts/07_evaluate.py $EV --adapter outputs/$EXP --test_file data/test/test.jsonl --exp_name $EXP > logs/eval_$EXP.log 2>&1
log "完成评测：$EXP"
$PY scripts/10_summarize.py > /dev/null 2>&1 || true
log "全部完成"
