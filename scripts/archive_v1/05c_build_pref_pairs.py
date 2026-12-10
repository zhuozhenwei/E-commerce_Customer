"""Step 5c: score sampled candidates with the SOP labels and build DPO preference pairs -> data/dpo_hard/

输入：04_gen_candidates.py 对 05b 问题池的采样结果（每题 n 个回答，字段 responses）。
判定（沿用 metrics.evaluate_item，与评测口径一致），另加两条防 reward hacking 的约束：
  * oos / unseen_item：关键词规则判断不了“是否真的在拒答”，采样一律判为差，chosen 固定用金标拒答；
  * 不需要转人工的普通题：回答提到转人工（且标准答案本身不含此类字样）-> 视为过度拒答，判为差。

每个问题最多出一对：
  onpolicy       有好有差：chosen = 最好的采样，rejected = 最差的采样（纯 on-policy）
  gold_vs_policy 全差：chosen = SOP 金标答案（off-policy，需配合 RPO），rejected = 最差的采样
  anti_refusal   普通题全好：chosen = 最好的采样，rejected = “无法确认/转人工”式拒答（防过度拒答；--no_antirefusal 关闭）
  其它全好的题跳过（没有可学的偏好信号）

  python scripts/05c_build_pref_pairs.py                    # -> train.jsonl / val.jsonl / pref_stats.json
  python scripts/05c_build_pref_pairs.py --no_antirefusal --tag noanti
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ecs.io_utils import read_jsonl, write_json, write_jsonl  # noqa: E402
from ecs.metrics import evaluate_item, mentions_transfer  # noqa: E402
from ecs.sop import OPENERS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNSURE_SUBSETS = ("oos", "unseen_item")


def _load_05b():
    spec = importlib.util.spec_from_file_location("dpo_prompts", os.path.join(ROOT, "scripts", "05b_build_dpo_prompts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def judge(resp: str, r: dict):
    """返回 (是否合格, 排序键)。排序键越大越好。"""
    e = evaluate_item(resp, r)
    good = bool(e["accurate"])
    if r["subset"] in UNSURE_SUBSETS:
        # 关键词规则无法判断“是否真的在拒答”（实测：答非所问但含“专员”的回答会被判合格），
        # 且 SFT 模型在这两类上的采样正确率 <1%，因此一律不采信采样作 chosen：chosen 固定为金标拒答，
        # rejected 取排序最差（关键词覆盖为 0、编造最明显）的采样
        good = False
    elif not r["transfer"] and e["transfer"] and not mentions_transfer(r["reference"]):
        # 普通题却推给人工 -> 过度拒答（标准答案本身含“专员”等字样的，如物流异常“专员联系您”，不算）
        good = False
    key = (good, e["coverage"], not e["forbidden"], not e["repetitive"], e["satisfaction"])
    return good, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=os.path.join(ROOT, "data", "dpo_hard", "candidates.jsonl"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data", "dpo_hard", "prompts.jsonl"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "data", "dpo_hard"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no_antirefusal", action="store_true")
    ap.add_argument("--val_ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    refusals = _load_05b().UNSURE_ANSWERS

    rows = read_jsonl(args.inp)
    # 标签以 05b 的 prompts.jsonl 为准（修改拒答措辞等只需重跑 05b，无需重新采样）；按 id 覆盖并校验问句一致
    if os.path.exists(args.prompts):
        src = {p["id"]: p for p in read_jsonl(args.prompts)}
        for r in rows:
            p = src[r["id"]]
            assert (p["instruction"], p["input"]) == (r["instruction"], r["input"]), r["id"]
            r.update({k: p[k] for k in ("reference", "keypoints", "forbidden", "transfer")})
    pairs = []
    diag = defaultdict(Counter)
    for r in rows:
        s = r["subset"]
        resps = [x for x in r["responses"] if x and x.strip()]
        judged = sorted(((judge(x, r), x) for x in resps), key=lambda t: t[0][1], reverse=True)
        goods = [x for (g, _), x in judged if g]
        bads = [x for (g, _), x in judged if not g]
        d = diag[s]
        d["prompts"] += 1
        d["samples"] += len(resps)
        d["good_samples"] += len(goods)
        d["all_good" if not bads else ("all_bad" if not goods else "mixed")] += 1

        chosen = rejected = kind = None
        if goods and bads:
            chosen, rejected, kind = goods[0], bads[-1], "onpolicy"
        elif bads:
            chosen, rejected, kind = r["reference"], bads[-1], "gold_vs_policy"
        elif goods and s == "normal" and not r["transfer"] and not args.no_antirefusal:
            chosen = goods[0]
            rejected = f"{rng.choice(OPENERS)}{rng.choice(refusals)}".strip()
            kind = "anti_refusal"
        if not kind or chosen.strip() == rejected.strip():
            d["skipped"] += 1
            continue
        d[kind] += 1
        pairs.append({"id": r["id"], "instruction": r["instruction"], "input": r.get("input", ""),
                      "history": r.get("history", []), "chosen": chosen, "rejected": rejected,
                      "meta": {"subset": s, "intent": r["intent"], "pair_type": kind,
                               "n_good": len(goods), "n_samples": len(resps)}})

    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * args.val_ratio))
    suffix = f"_{args.tag}" if args.tag else ""
    write_jsonl(os.path.join(args.out_dir, f"val{suffix}.jsonl"), pairs[:n_val])
    write_jsonl(os.path.join(args.out_dir, f"train{suffix}.jsonl"), pairs[n_val:])

    by_subset = {}
    for s, d in diag.items():
        by_subset[s] = {"prompts": d["prompts"], "sample_acc": round(d["good_samples"] / max(1, d["samples"]), 3),
                        "all_good": d["all_good"], "mixed": d["mixed"], "all_bad": d["all_bad"],
                        "pairs": {k: d[k] for k in ("onpolicy", "gold_vs_policy", "anti_refusal", "skipped") if d[k]}}
    stats = {"inp": os.path.relpath(args.inp, ROOT), "pairs": len(pairs), "train": len(pairs) - n_val, "val": n_val,
             "antirefusal": not args.no_antirefusal,
             "pair_type": dict(Counter(p["meta"]["pair_type"] for p in pairs)), "by_subset": by_subset}
    write_json(os.path.join(args.out_dir, f"pref_stats{suffix}.json"), stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
