#!/usr/bin/env bash
# v3（12-07）：在 SFT aug 上重跑 DPO，与 v2 的唯一差别在 oos / unseen：
#   * 问题池换成 SFT aug 没见过的问题 / 商品（05b --fresh_refusal -> prompts_v3.jsonl，其余 2000 题与 v2 相同）
#   * 05c 用 is_true_refusal 严格判定真拒答，构造“拒答 vs 编造”的 on-policy 对，全拒答的题跳过
#     （v2 的“一律判差 + 金标 chosen”让 865/868 对的 rejected 本身是正确拒答，oos 71.2% -> 42.5%）
# DPO 超参与 8b_dpo_main / 8b_dpo_v2 完全一致
set -euo pipefail
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src
PY=../envs/project1/bin/python
M=../models/Qwen3-8B
SFT=8b_sft_r16_all_aug
EXP=8b_dpo_v3
EV="--backend hf --model $M --load_4bit --batch_size 8 --max_new_tokens 256"
log() { echo "[$(date '+%F %T')] $*"; }

C=data/dpo_hard/candidates_v3.jsonl
if [[ ! -s $C ]]; then
  log "开始采样（$SFT，prompts_v3）"
  $PY -u scripts/04_gen_candidates.py --backend vllm --model $M --adapter outputs/$SFT \
    --inp data/dpo_hard/prompts_v3.jsonl --out $C --n_queries 100000 --n 4 --temperature 0.9 --top_p 0.95 \
    --max_lora_rank 16 --enforce_eager --max_model_len 2048 --gpu_memory_utilization 0.92 > logs/dpo_sampling_v3.log 2>&1
  log "采样完成"
fi
$PY scripts/05c_build_pref_pairs.py --inp $C --prompts data/dpo_hard/prompts_v3.jsonl --tag v3 > logs/05c_v3.log 2>&1
log "偏好对：$(python3 -c 'import json;s=json.load(open("data/dpo_hard/pref_stats_v3.json"));print(s["pairs"],s["pair_type"])')"

if [[ -s outputs/$EXP/adapter_model.safetensors ]]; then log "跳过已完成：$EXP"; else
  [[ -e outputs/$EXP ]] && { log "outputs/$EXP 不完整，停止"; exit 1; }
  log "开始训练：$EXP"
  $PY -u scripts/06_train_dpo.py --qlora --model_name_or_path $M --sft_adapter outputs/$SFT \
    --train_file data/dpo_hard/train_v3.jsonl --val_file data/dpo_hard/val_v3.jsonl \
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
