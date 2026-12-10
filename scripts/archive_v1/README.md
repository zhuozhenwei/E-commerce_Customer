# DPO v1（8b_dpo_main）当时使用的脚本版本（12-06 15:20）

scripts/ 下的 05b / 05c 之后已改为 v2 / v3 版本，这里保留 v1 原样，便于对照阅读。
已验证（12-07）：用这两个文件重跑，可逐字节复现 data/dpo_hard/prompts.v1.jsonl、train.jsonl、val.jsonl、pref_stats.json。

- 05b_build_dpo_prompts.py：3000 题问题池（无 window / contrast 字段，无 --fresh_refusal）
- 05c_build_pref_pairs.py ：oos / unseen 采样一律判差（相当于新版 --oos_mode gold）；无 window_contrast、无 date_calc 方向平衡

复现方法：脚本靠自身位置推断项目根目录，需先拷回 scripts/ 再运行，例如
  cp scripts/archive_v1/05c_build_pref_pairs.py scripts/_v1_05c.py
  python scripts/_v1_05c.py --inp data/dpo_hard/candidates.jsonl --prompts data/dpo_hard/prompts.v1.jsonl --out_dir /tmp/v1
