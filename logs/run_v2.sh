#!/usr/bin/env bash
# v2 修正流水线（12-06）：
#   1. SFT 补 600 条拒答数据 -> 8b_sft_r16_all_aug（超参与 8b_sft_r16_all 完全一致）
#   2. 用新 SFT 采样 -> 05c v2（时效题反向负例 + 方向平衡）-> 8b_dpo_v2（超参与 8b_dpo_main 一致）
#   3. 消融：旧 SFT + v2 偏好数据 -> 8b_dpo_v2_oldsft（拆开“补 SFT 拒答”和“平衡偏好对”两个修正各自的贡献）
# 每步完成后跳过（重跑安全）；评测统一 HF 4bit bs8、v2 指标（带时效结论/天数检查）
set -euo pipefail
cd /data2/llm-cs-rag-serving/project1_ecom_cs_sft_dpo
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src
PY=../envs/project1/bin/python
M=../models/Qwen3-8B
EV="--backend hf --model $M --load_4bit --batch_size 8 --max_new_tokens 256"
log() { echo "[$(date '+%F %T')] $*"; }
done_adapter() { [[ -s outputs/$1/train_summary.json && -s outputs/$1/adapter_model.safetensors ]]; }

evaluate() {  # $1 = adapter 目录名
  local a=$1
  [[ -s results/metrics_hard_$a.json && -s results/preds_hard_$a.jsonl && results/preds_hard_$a.jsonl -nt outputs/$a/adapter_model.safetensors ]] \
    || $PY -u scripts/07_evaluate.py $EV --adapter outputs/$a --test_file data/test/test_hard.jsonl --exp_name hard_$a > logs/eval_hard_$a.log 2>&1
  log "完成评测：hard_$a"
  [[ -s results/preds_$a.jsonl && results/preds_$a.jsonl -nt outputs/$a/adapter_model.safetensors ]] \
    || $PY -u scripts/07_evaluate.py $EV --adapter outputs/$a --test_file data/test/test.jsonl --exp_name $a > logs/eval_$a.log 2>&1
  log "完成评测：$a"
}

train_dpo() {  # $1 = exp  $2 = sft adapter  $3 = pair tag
  local exp=$1 sft=$2 tag=$3
  if done_adapter $exp; then log "跳过已完成：$exp"; return; fi
  [[ -e outputs/$exp ]] && { log "outputs/$exp 不完整，停止"; exit 1; }
  log "开始训练：$exp"
  $PY -u scripts/06_train_dpo.py --qlora --model_name_or_path $M --sft_adapter outputs/$sft \
    --train_file data/dpo_hard/train_$tag.jsonl --val_file data/dpo_hard/val_$tag.jsonl \
    --beta 0.1 --rpo_alpha 0.5 --lr 5e-6 --epochs 2 --batch_size 1 --grad_accum 16 --seed 42 \
    --exp_name $exp > logs/$exp.log 2>&1
  log "训练完成：$exp"
}

# ---------- 1. SFT + 拒答增强 ----------
SFT=8b_sft_r16_all_aug
[[ -s data/sft_aug/train.jsonl ]] || $PY scripts/01c_augment_sft_refusal.py > logs/01c.log 2>&1
if done_adapter $SFT; then log "跳过已完成：$SFT"; else
  [[ -e outputs/$SFT ]] && { log "outputs/$SFT 不完整，停止"; exit 1; }
  log "开始训练：$SFT"
  $PY -u scripts/03_train_sft.py --model_name_or_path $M --qlora --lora_r 16 --target_modules all-linear \
    --train_file data/sft_aug/train.jsonl --val_file data/sft_aug/val.jsonl \
    --batch_size 2 --grad_accum 8 --max_len 1024 --epochs 3 --lr 2e-4 --seed 42 \
    --exp_name $SFT > logs/$SFT.log 2>&1
  log "训练完成：$SFT"
fi
evaluate $SFT

# ---------- 2. 新 SFT 采样 + v2 偏好对 + DPO ----------
C=data/dpo_hard/candidates_aug.jsonl
if [[ ! -s $C ]]; then
  log "开始采样（$SFT）"
  $PY -u scripts/04_gen_candidates.py --backend vllm --model $M --adapter outputs/$SFT \
    --inp data/dpo_hard/prompts.jsonl --out $C --n_queries 100000 --n 4 --temperature 0.9 --top_p 0.95 \
    --max_lora_rank 16 --enforce_eager --max_model_len 2048 --gpu_memory_utilization 0.92 > logs/dpo_sampling_aug.log 2>&1
  log "采样完成"
fi
$PY scripts/05c_build_pref_pairs.py --inp $C --tag v2 > logs/05c_v2.log 2>&1
train_dpo 8b_dpo_v2 $SFT v2
evaluate 8b_dpo_v2

# ---------- 3. 消融：旧 SFT + v2 偏好数据（旧采样，v2 判定/平衡）----------
$PY scripts/05c_build_pref_pairs.py --inp data/dpo_hard/candidates.jsonl --tag v2old > logs/05c_v2old.log 2>&1
train_dpo 8b_dpo_v2_oldsft 8b_sft_r16_all v2old
evaluate 8b_dpo_v2_oldsft

$PY scripts/10_summarize.py > /dev/null 2>&1 || true
log "全部完成"
