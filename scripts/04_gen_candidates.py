"""Step 4: sample 2-3 candidate answers per query from the SFT model (for preference annotation).

  python scripts/04_gen_candidates.py --backend vllm --adapter outputs/sft_qlora_r16 --n_queries 2500 --n 3
Output: data/dpo/candidates.jsonl  {id, instruction, input, history, meta, responses:[...]}
"""
from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ecs.generation import get_generator  # noqa: E402
from ecs.io_utils import read_jsonl, write_jsonl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="vllm", choices=["hf", "vllm", "openai"])
    ap.add_argument("--model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3-8B"))
    ap.add_argument("--adapter", default=os.path.join(ROOT, "outputs", "sft_qlora_r16"))
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--inp", default=os.path.join(ROOT, "data", "sft", "train.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "dpo", "candidates.jsonl"))
    ap.add_argument("--n_queries", type=int, default=2500)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    # vLLM 显存相关（3090 24GB 跑 bf16 8B 时用：--max_lora_rank 16 --enforce_eager --max_model_len 2048）
    ap.add_argument("--max_lora_rank", type=int, default=None, help="与 adapter 的 r 一致即可，默认 64 会多占显存")
    ap.add_argument("--gpu_memory_utilization", type=float, default=None)
    ap.add_argument("--max_model_len", type=int, default=None)
    ap.add_argument("--max_num_seqs", type=int, default=None)
    ap.add_argument("--enforce_eager", action="store_true", help="跳过 CUDA graph 捕获，省显存但稍慢")
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    random.Random(args.seed).shuffle(rows)
    rows = rows[:args.n_queries]
    gen = get_generator(args.backend, args.model, args.adapter, base_url=args.base_url,
                        max_lora_rank=args.max_lora_rank, gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                        enforce_eager=args.enforce_eager or None, seed=args.seed)
    outs = gen.generate(rows, n=args.n, temperature=args.temperature, top_p=args.top_p)
    n = write_jsonl(args.out, [{**r, "responses": o} for r, o in zip(rows, outs)])
    print(f"wrote {n} queries x {args.n} responses -> {args.out}")


if __name__ == "__main__":
    main()
