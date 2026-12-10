"""Step 1c: add "I can't confirm this -> detail page / human agent" samples to the SFT data -> data/sft_aug/

为什么要在 SFT 阶段补：v1 DPO（8b_dpo_main）在 1000 个 oos / unseen_item 问题上用金标拒答作 chosen，
验证集偏好准确率 96.5%，但 test_hard 上 oos 2.5% -> 10%、unseen_item 0% -> 2.5%，贪心解码几乎没变。
原 SFT 数据里没有一条“无法确认”的回答，金标拒答在策略模型下概率极低（off-policy），
DPO 只能拉开相对 margin，翻转不了 argmax。所以先让 SFT 模型“会说不知道”，再让 DPO 去校准“什么时候说”。

数据来源：复用 05b 的生成器（OOS_TRAIN 30 个问题、UNSEEN_TRAIN 18 个虚构商品、各自的拒答措辞），
与 test_hard 的 oos 问题列表 / unseen 商品不相交（05b 内已断言）；另做一次问句级去重检查。

  python scripts/01c_augment_sft_refusal.py                 # 默认 oos 300 + unseen 300
  python scripts/03_train_sft.py --train_file data/sft_aug/train.jsonl ...
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ecs.io_utils import read_jsonl, write_json, write_jsonl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_oos", type=int, default=300)
    ap.add_argument("--n_unseen", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--src_dir", default=os.path.join(ROOT, "data", "sft"))
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "data", "sft_aug"))
    args = ap.parse_args()

    dpo = _load("dpo_prompts", "05b_build_dpo_prompts.py")
    train = read_jsonl(os.path.join(args.src_dir, "train.jsonl"))
    test_q = {r["instruction"] for f in ("test.jsonl", "test_hard.jsonl")
              for r in read_jsonl(os.path.join(ROOT, "data", "test", f))}
    seen = {(r["instruction"], r.get("input", "")) for r in train}

    aug, rejected = [], Counter()
    for subset, gen, n in (("oos", dpo.gen_oos, args.n_oos), ("unseen_item", dpo.gen_unseen, args.n_unseen)):
        rng = random.Random(f"sftaug-{args.seed}-{subset}")
        got = tries = 0
        while got < n and tries < n * 200:
            tries += 1
            r = gen(rng)
            key = (r["instruction"], r["input"])
            if r["instruction"] in test_q:
                rejected[f"{subset}:query_in_test"] += 1
                continue
            if key in seen:
                rejected[f"{subset}:dup"] += 1
                continue
            seen.add(key)
            aug.append({"id": f"sftaug-{len(aug):05d}", "instruction": r["instruction"], "input": r["input"],
                        "output": r["reference"], "history": [],
                        "meta": {"intent": r["intent"], "domain": r["domain"], "keypoints": r["keypoints"],
                                 "forbidden": r["forbidden"], "transfer": r["transfer"], "policy_version": "2026-09",
                                 "source": "refusal_aug", "noise": None, "subset": subset}})
            got += 1
        if got < n:
            print(f"[warn] {subset}: only {got}/{n}")

    rows = train + aug
    random.Random(args.seed).shuffle(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), rows)
    # 验证集保持原样，eval_loss 与 v1 SFT 可比
    shutil.copy(os.path.join(args.src_dir, "val.jsonl"), os.path.join(args.out_dir, "val.jsonl"))
    stats = {"orig_train": len(train), "added": len(aug), "total": len(rows),
             "added_ratio": round(len(aug) / len(rows), 4),
             "added_by_subset": dict(Counter(a["meta"]["subset"] for a in aug)),
             "distinct_added_queries": len({a["instruction"] for a in aug}), "rejected": dict(rejected),
             "example": {s: next(a for a in aug if a["meta"]["subset"] == s)
                         for s in ("oos", "unseen_item")}}
    write_json(os.path.join(args.out_dir, "aug_stats.json"), stats)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
