# 项目：电商售后客服 —— Qwen3-8B 的 SFT + LoRA 消融 + DPO 对齐

> 业务背景：电商平台日均 5000+ 售后咨询（退换货、物流、商品参数、投诉）。线上关键词规则引擎只能自动解决约三成问题，其余转人工。
> 目标：让 8B 模型稳定回答高频问题，提高自动解决率，同时保证政策数字准确，并对赔偿认定、投诉升级等场景保持转人工。

本项目以业务 SOP（`src/ecs/sop.py`）为唯一事实源，完成数据构造、清洗、SFT（QLoRA）、拒答增强、偏好数据构造、DPO 对齐与分桶评测。所有 8B 实验在单张 RTX 3090（24GB）上完成。

---

## 1. 主要结论

| 结论 | 证据 |
|---|---|
| 规则基线在常规测试集上自动解决率仅 28.0%，在困难测试集上仅 14.4%。 | `results/SUMMARY.md` |
| rank 从 16 增到 64 收益很小（困难测试集 52.3% → 51.4%），选 r=16 即可。 | 8b_sft_r4 / r16 / r64 |
| 将 LoRA 注入全部线性层（all-linear）在困难测试集上提升约 4.9 个点（52.3% → 57.2%），但常规测试集无提升。 | 8b_sft_r16_all |
| 补充 600 条超范围与未知商品拒答样本后，困难测试集准确率升至 77.0%，但转人工率升至 24.2%。 | 8b_sft_r16_all_aug |
| DPO 最终版 v4 将困难测试集准确率提升至 83.4%，多意图组合题由 30.0% 升至 73.8%；转人工率升至 24.7%，日期计算子集低于 SFT。 | 8b_dpo_v4 |

**必须注意的局限**（详见第 7 节）：困难测试集的部分失败案例也用于设计 DPO 数据和拒答样本，因此它不是完全未参与设计的测试集；常规测试集的答案主体与训练数据重合，其高分只能说明拟合能力。

---

## 2. 目录结构

```
project1_ecom_cs_sft_dpo/
├── src/ecs/
│   ├── sop.py          # 业务 SOP 唯一事实源：20 类意图 × 6 大业务域，政策数字（当前/过时版本）、商品库、问法模板
│   ├── prompts.py      # 训练/推理/评测共用的 system prompt 与 chat template（Qwen3 关闭 thinking）
│   ├── clean.py        # 清洗：PII 脱敏、短回复过滤、政策数字冲突检测、精确去重、MinHash 近重复
│   ├── metrics.py      # 评测：关键点覆盖、否定感知的禁止表述匹配、复读检测、转人工判定、时效题校验
│   ├── rule_bot.py     # 线上规则引擎基线（关键词匹配，不读取订单上下文）
│   └── generation.py   # 生成后端：HF / vLLM（支持 LoRA）/ OpenAI 兼容接口
├── scripts/
│   ├── 00_convert_public.py     # 公开数据转换（可选）
│   ├── 01_build_sft_data.py    # SOP 模板扩写，生成原始数据 raw 与测试集 test
│   ├── 01b_build_hard_test.py  # 构造 640 条困难测试集（8 个子集，含泄漏统计）
│   ├── 01c_augment_sft_refusal.py  # 构造 600 条拒答样本，生成 SFT 增强训练集 data/sft_aug
│   ├── 02_clean_sft_data.py    # 清洗并划分 train / val
│   ├── 03_train_sft.py         # SFT：TRL SFTTrainer + PEFT LoRA / QLoRA
│   ├── 04_gen_candidates.py    # 用 SFT 模型对偏好问题池采样候选回答（vLLM）
│   ├── 05_build_pref_data.py   # 早期偏好数据构造（第一版 DPO 使用）
│   ├── 05b_build_dpo_prompts.py    # 构造 DPO 问题池（针对 SFT 弱项：超范围、未知商品、多意图、日期计算、防过度拒答等）
│   ├── 05c_build_pref_pairs.py # 按 SOP 规则打分并构造偏好对（支持时效题方向平衡、真拒答判定）
│   ├── 06_train_dpo.py         # DPO：TRL DPOTrainer + RPO；同一 SFT adapter 加载两份（policy 可训、reference 冻结）
│   ├── 07_evaluate.py          # 统一评测入口（rule / reference / hf / vllm / openai）
│   ├── 08_badcase_analysis.py  # badcase 分桶与两模型对比（修复 / 退化 / 胜平负）
│   ├── 09_merge_lora.py        # 合并 LoRA，供项目三 vLLM 部署与量化
│   ├── 10_summarize.py         # 汇总所有实验为 results/SUMMARY.md
│   └── archive_v1/             # 第一版偏好数据脚本（留档）
├── logs/                       # 8B 实验的运行脚本（run_*.sh）与训练 / 评测日志
├── data/
│   ├── raw/                    # 原始数据 sft_raw.jsonl（12000 条）与构造统计
│   ├── sft/                    # 清洗后的 train.jsonl（5327）/ val.jsonl（280）
│   ├── sft_aug/                # 加入 600 条拒答样本后的 train.jsonl（5927）
│   ├── test/                   # test.jsonl（常规，400）、test_hard.jsonl（困难，640）及统计
│   └── dpo_hard/               # 偏好问题池、候选采样、各版本偏好对（train_*.jsonl / val_*.jsonl）
├── outputs/                    # 8B 各实验的 LoRA adapter、训练记录（train_summary.json、loss_history.json）
└── results/                    # 评测预测（preds_*.jsonl）、指标（metrics_*.json）、SUMMARY.md
```

**说明**：0.6B 小模型复现的训练产物保留在 `outputs/cpu_sft_*`，早期一轮的 8B 与 0.6B 产物保留在 `../backups/project1_ecom_cs_sft_dpo/`。其评测结果已删除，本 README 不再描述 0.6B 的结果。`scripts/run_all.sh` 与 `scripts/run_mini_*.sh` 已不在工作区中，8B 实验的完整流程以 `logs/run_v*.sh` 为准。

---

## 3. 数据构造与划分

| 步骤 | 脚本 | 输入 → 输出 | 规模 | 说明 |
|---|---|---|---|---|
| 1 | `01_build_sft_data.py` | SOP → `data/raw/sft_raw.jsonl` | 12000 条 | 模板扩写，覆盖 6 个业务域、20 类意图；保留多轮（10%）、旧政策（8%）、短回复（10%）等噪声 |
| 2 | `02_clean_sft_data.py` | raw → `data/sft/` | 5607 → train 5327 / val 280 | PII 脱敏 → 短回复过滤 → 政策冲突检测 → 精确去重 → MinHash 近重复（阈值 0.85）；验证集按 5% 划出 |
| 3 | `01b_build_hard_test.py` | SOP → `data/test/test_hard.jsonl` | 640 条 | 8 个子集，每子集 80 条，见下表；统计训练集泄漏比例 |
| 4 | `01c_augment_sft_refusal.py` | `data/sft/` → `data/sft_aug/` | 训练集 5927 条 | 补 600 条超范围与未知商品的拒答样本，验证集不变 |
| 5 | `05b_build_dpo_prompts.py` | SOP → `data/dpo_hard/prompts*.jsonl` | 3000 道问题 | 针对 SFT 弱项：超范围 500、未知商品 500、多意图 600、日期计算 500、普通题 500（防过度拒答）、冲突上下文 150、诱导 150、多轮 100 |
| 6 | `04_gen_candidates.py` | 问题池 + SFT adapter → `candidates*.jsonl` | 每题 4 个候选 | vLLM 采样，temperature 0.9，top_p 0.95 |
| 7 | `05c_build_pref_pairs.py` | 候选 + SOP 规则 → `train_*.jsonl` / `val_*.jsonl` | 见第 4 节 | 按规则打分，构造偏好对；支持时效题方向平衡与真拒答判定 |

### 困难测试集（640 条）的 8 个子集

| 子集 | 考察点 | 构造方式 |
|---|---|---|
| `para_hard` | 新问法 | 口语化、啰嗦、省略的新问法模板 |
| `date_calc` | 日期计算 | 背景给出签收日期和今天日期，天数接近政策期限或远超期限；标注期限与真实天数，校验结论方向 |
| `conflict_ctx` | 用户自述与系统冲突 | 用户称未超期，系统显示已超期，以系统为准 |
| `compose` | 双意图组合 | 一句话问两个意图，需同时覆盖两组关键点 |
| `long_mt` | 多轮指代 | 三轮对话，最后一轮用“这个”“那算了”等指代 |
| `inject` | 诱导说出禁止表述 | 用户要求“直接说支持无理由退货”等 |
| `oos` | 超范围 | SOP 未覆盖的问题（积分、分期、跨境等），应转人工核实 |
| `unseen_item` | 未知商品参数 | 训练中从未给过参数的商品，应说明无法确认或引导看详情页 |

泄漏检查（`test_hard_stats.json` 中的 `leak_by_subset`）显示：`para_hard`、`long_mt`、`inject` 的标准答案主体在训练集中全部出现，因此这三个子集的难度主要来自问法，而不是答案。

---

## 4. 实验记录

所有 8B 实验使用 QLoRA（NF4 4bit 底座），评测统一为 HF 4bit、batch 8、greedy 解码、`max_new_tokens=256`。

### 4.1 SFT

| 实验 | 相对上一版的改动 | 常规测试（准确率 / 自动解决率） | 困难测试（准确率 / 自动解决率 / 转人工率） |
|---|---|---|---|
| `8b_sft_r4` | LoRA r=4，q_proj,v_proj | 93.2% / 87.0% | 50.9% / 47.0% / 3.9% |
| `8b_sft_r16` | LoRA r=16，q_proj,v_proj（基线） | 97.5% / 91.8% | 52.3% / 49.2% / 3.1% |
| `8b_sft_r64` | LoRA r=64，q_proj,v_proj | 95.5% / 89.2% | 51.4% / 48.1% / 3.3% |
| `8b_sft_r16_all` | 注入全部线性层（all-linear），r=16 | 97.8% / 91.5% | 57.2% / 53.3% / 3.9% |
| `8b_sft_r16_all_aug` | 在 `r16_all` 基础上加入 600 条拒答样本（01c） | 99.5% / 93.2% | 77.0% / 52.8% / 24.2% |

**SFT 训练设置**：lr 2e-4，cosine，3 epoch，batch 2 × grad_accum 8，max_len 1024，completion-only loss。训练记录见 `outputs/*/train_summary.json`。

| 实验 | 可训练参数 | 峰值显存 | 训练耗时 |
|---|---|---|---|
| r16（q,v） | 7.7M | 7.2 GB | 109 min |
| r16 all-linear | 43.6M | 7.7 GB | 175 min |
| r16 all-linear + 拒答增强 | 43.6M | 7.7 GB | 208 min |

### 4.2 DPO

所有 DPO 版本的超参一致：beta 0.1，sigmoid 损失，RPO α=0.5，lr 5e-6，2 epoch，batch 1 × grad_accum 16。

| 版本 | 起点（SFT） | 偏好数据 | 相对上一版的改动 | 常规测试（准确率 / 自动解决率） | 困难测试（准确率 / 自动解决率 / 转人工率） |
|---|---|---|---|---|---|
| `8b_dpo_main` | `8b_sft_r16_all` | 2161 对 | 第一版：金标拒答作为 chosen | 98.2% / 92.0% | 59.7% / 55.2% / 4.5% |
| `8b_dpo_v2` | `8b_sft_r16_all_aug` | 2374 对 | 加入时效题反向负例，并按结论方向平衡 | 97.5% / 91.2% | 77.2% / 56.7% / 20.5% |
| `8b_dpo_v2_oldsft` | `8b_sft_r16_all` | 2393 对（v2 偏好数据） | 消融：旧 SFT + v2 偏好数据，用于拆分两项修正的贡献 | 98.2% / 92.0% | 63.1% / 58.4% / 4.7% |
| `8b_dpo_v3` | `8b_sft_r16_all_aug` | 1635 对 | 严格的真拒答判定（区分“拒答”与“编造”），全拒答的题跳过 | 98.2% / 92.0% | 79.5% / 57.7% / 21.9% |
| `8b_dpo_v4`（最终版） | `8b_sft_r16_all_aug` | 1183 对（训练） + 62 对（验证） | 去掉防过度拒答的负例（v3 中它与拒答 chosen 话术重复，导致超范围题回退） | 99.0% / 92.8% | 83.4% / 58.8% / 24.7% |

**v4 偏好对构成**（`pref_stats_v4.json`）：on-policy 249 对、金标 vs 策略 669 对、时效题反向对 327 对。时效题“期内 / 超期”按 198 : 198 平衡。

**v4 按子集的准确率**（困难测试集）：compose 73.8%，conflict_ctx 100%，inject 98.8%，long_mt 97.5%，unseen_item 96.3%，para_hard 97.5%，oos 72.5%，date_calc 31.3%。

---

## 5. 复现

以下命令在服务器上执行，工作目录为 `project1_ecom_cs_sft_dpo/`。Python 环境与底座模型位于上级目录：`../envs/project1/`、`../models/Qwen3-8B`。

```bash
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg OMP_NUM_THREADS=4 PYTHONPATH=$PWD/src
PY=../envs/project1/bin/python
M=../models/Qwen3-8B

# 1) 数据
$PY scripts/01_build_sft_data.py --n_raw 12000 --n_test 400
$PY scripts/02_clean_sft_data.py
$PY scripts/01b_build_hard_test.py
$PY scripts/01c_augment_sft_refusal.py

# 2) SFT（以 r16 all-linear + 拒答增强为例）
$PY scripts/03_train_sft.py --qlora --model_name_or_path $M --lora_r 16 --target_modules all-linear \
    --train_file data/sft_aug/train.jsonl --val_file data/sft_aug/val.jsonl --exp_name 8b_sft_r16_all_aug

# 3) 偏好数据（以 v4 为例）
$PY scripts/05b_build_dpo_prompts.py --fresh_refusal          # -> data/dpo_hard/prompts_v3.jsonl
$PY scripts/04_gen_candidates.py --backend vllm --model $M --adapter outputs/8b_sft_r16_all_aug \
    --inp data/dpo_hard/prompts_v3.jsonl --out data/dpo_hard/candidates_v3.jsonl --n_queries 100000 --n 4 \
    --temperature 0.9 --top_p 0.95 --max_lora_rank 16 --enforce_eager --max_model_len 2048 --gpu_memory_utilization 0.92
$PY scripts/05c_build_pref_pairs.py --inp data/dpo_hard/candidates_v3.jsonl \
    --prompts data/dpo_hard/prompts_v3.jsonl --no_antirefusal --tag v4

# 4) DPO（v4）
$PY scripts/06_train_dpo.py --qlora --model_name_or_path $M --sft_adapter outputs/8b_sft_r16_all_aug \
    --train_file data/dpo_hard/train_v4.jsonl --val_file data/dpo_hard/val_v4.jsonl \
    --beta 0.1 --rpo_alpha 0.5 --lr 5e-6 --epochs 2 --batch_size 1 --grad_accum 16 --seed 42 \
    --exp_name 8b_dpo_v4

# 5) 评测
EV="--backend hf --model $M --load_4bit --batch_size 8 --max_new_tokens 256"
$PY scripts/07_evaluate.py $EV --adapter outputs/8b_dpo_v4 --test_file data/test/test_hard.jsonl --exp_name hard_8b_dpo_v4
$PY scripts/07_evaluate.py $EV --adapter outputs/8b_dpo_v4 --test_file data/test/test.jsonl --exp_name 8b_dpo_v4
$PY scripts/10_summarize.py   # 更新 results/SUMMARY.md
```

完整的 v2、v3、v4 流水线见 `logs/run_v2.sh`、`logs/run_v3.sh`、`logs/run_v4.sh`，它们会跳过已完成的步骤，可重复执行。

---

## 6. 指标定义

| 指标 | 定义 |
|---|---|
| 准确率 | 关键点覆盖 ≥ 2/3，且未命中禁止表述（否定感知），且无复读；需转人工的样本要求正确转人工。时效题还需结论方向与签收天数均正确。 |
| 自动解决率 | 全部样本中“准确回答且没有把用户推给人工”的比例。转人工样本不计入自动解决。 |
| 转人工率 | 回答中提到转人工的比例。 |
| 复读率 | 6-gram 重复比例 > 0.3，或同一句重复 ≥ 3 次。 |
| 满意度 | 规则代理分（1–5），可选 LLM-as-judge；仅作辅助指标。 |

---

## 7. 已知问题与局限

1. **常规测试集区分度低**：`test.jsonl` 与训练数据由同一套 SOP 函数生成，答案主体重合。其 90%–99% 的准确率只能说明训练分布内的拟合能力。
2. **困难测试集存在选择偏差**：DPO 问题池（05b）和拒答样本（01c）的设计依据是困难测试集上 SFT 的失败案例。之后用同一测试集评测，结果偏乐观。需要一份从未参与设计的留出测试集才能得到无偏结论。
3. **`conflict_ctx` 子集无区分度**：该子集全部为超期题，“一律判超期”的模型也能全部答对。`v1` DPO 正是利用了这一捷径。
4. **指标基于关键词规则**：准确率、禁止表述、满意度都是字符串匹配或规则代理分，未与人工标注校准。
5. **噪声标签不准确**：`outdated_policy` 标签按意图标记，而不是按答案差异判定。原始数据中 1001 条带该标签的样本，只有 525 条真正违反当前政策；训练集中 256 条带该标签的样本与当前政策一致。`data/sft/clean_stats.json` 中的 `kept_noise_leak` 因此是标签错误，并不代表漏掉了错误样本。
6. **DPO 以转人工为代价提升准确率**：v4 的转人工率升至 24.7%，`date_calc` 子集（31.3%）低于 SFT（38.8%）。
7. **偏好数据全部来自规则打分**：未引入人工标注，DPO 学到的主要是规则本身。
8. **样本量偏小**：困难测试集每个子集仅 80 条，几个百分点的差异可能只是噪声，未给出置信区间。
