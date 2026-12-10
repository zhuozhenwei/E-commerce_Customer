"""Automatic metrics for customer-service answers.

Definitions (keep them in the doc so that numbers are explainable in interview):
  * 准确率 accuracy      : 关键点覆盖率 >= 2/3 且未命中禁止表述且无复读；需转人工的样本则要求正确转人工
  * 自动解决率 resolve    : 非转人工样本中，模型“准确回答且没有把用户推给人工”的比例（分母为全部样本）
  * 满意度 satisfaction   : 1-5 分，默认规则代理分；可选 LLM-as-judge（--judge_api）
  * 复读率 repetition     : 6-gram 重复比例 > 0.3 或同一句子重复 >= 3 次
  * 时效题（样本带 window 字段，如 test_hard 的 date_calc / conflict_ctx）：在上面基础上，
    还要求“是否超期”的结论与真实签收天数一致，且回答里写出的“已签收 N 天”与真实天数相同。
    v1 只看关键词覆盖 >= 2/3，结论说反（期内说成超期）的回答也能过，DPO 正是钻了这个空子。
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from .sop import TRANSFER_HINTS

EMPATHY = ["抱歉", "理解", "不好意思", "久等", "麻烦"]
ACTION = ["【", "申请售后", "您可以", "请在", "请您", "点击", "提交", "联系"]

# 去掉所有空白（空格、换行）
def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")

# keypoint覆盖率
def keypoint_coverage(answer: str, keypoints: List[List[str]]) -> float:
    if not keypoints:
        return 1.0
    a = _norm(answer)
    hit = sum(1 for group in keypoints if any(_norm(k) in a for k in group))
    return hit / len(keypoints)


NEGATIONS = ("不", "无法", "没", "非", "未", "暂不", "不能")

# 禁止词匹配
def forbidden_hit(answer: str, forbidden: List[str]) -> bool:
    """Negation-aware: “不支持无理由退货” 不算命中禁止表述 “支持无理由退货”。"""
    a = _norm(answer)
    for f in forbidden or []:
        f = _norm(f)
        start = a.find(f)
        while start != -1:
            # 这里逻辑：找到禁止串后，向前看最多 2 个字；如果前面是否定词集合 `NEGATIONS = ("不", "无法", "没", "非", "未", "暂不", "不能")`，**不算命中禁止表述**
            prefix = a[max(0, start - 2):start]
            if not any(prefix.endswith(n) for n in NEGATIONS):
                return True
            start = a.find(f, start + 1)
    return False

# 是否提到转人工
def mentions_transfer(answer: str) -> bool:
    return any(h in answer for h in TRANSFER_HINTS)


def repetition_ratio(answer: str, n: int = 6) -> float:
    a = _norm(answer)
    if len(a) < n * 2:
        return 0.0
    grams = [a[i:i + n] for i in range(len(a) - n + 1)]
    c = Counter(grams)
    # 统计出现超过一次的片段所占比例
    repeated = sum(v for v in c.values() if v > 1)
    return repeated / len(grams)


def is_repetitive(answer: str) -> bool:
    if repetition_ratio(answer) > 0.3:
        return True
    # 同一句出现至少 3 次
    # 保留长度超过 3 个字符的句子，再检查完全相同的句子是否出现至少 3 次
    sents = [s for s in re.split(r"[。！？!?\n]", answer) if len(s.strip()) > 3]
    return any(v >= 3 for v in Counter(sents).values())


def satisfaction_proxy(answer: str, item: Dict, cov: float, rep: bool, forb: bool) -> float:
    score = 3.0
    # 投诉或退换货，且出现共情词
    if item.get("domain") in ("投诉", "退换货") and any(e in answer for e in EMPATHY):
        score += 0.5
    # 出现操作引导词
    if any(a in answer for a in ACTION):
        score += 0.5
    # 关键点覆盖
    score += 1.0 * cov - 0.5
    if rep: # 复读
        score -= 1.5
    if forb: # 命中禁止表述
        score -= 1.0
    if len(answer) > 220: # 回答超过 220 字符
        score -= 0.5
    if len(answer) < 20: # 回答少于 20 字符
        score -= 1.0
    if mentions_transfer(answer) and not item.get("transfer"): # 不需要转人工却提到转人工
        score -= 1.0
    # 最后限制在 1.0 <= score <= 5.0
    return max(1.0, min(5.0, score))


# 时效结论：回答里出现这些说法即视为“判定已超期”
BEYOND_RE = re.compile(r"超过\d*天|已超过|已经超过|已过|超出.{0,4}(?:期|天)|过了.{0,6}期")
# 回答里写出的签收天数（“已签收14天”“已经签收了5天”）；“签收后7天内”不算
STATED_DAYS_RE = re.compile(r"已(?:经)?签收(?:了)?(\d+)天")


def window_check(pred: str, window: Dict) -> Dict:
    """window = {"days": 真实签收天数, "limit": 政策期限}；期限当天算期内（与 SOP 的 days > limit 判超期一致）。"""
    a = _norm(pred)
    says_beyond = bool(BEYOND_RE.search(a))
    stated = [int(x) for x in STATED_DAYS_RE.findall(a)]
    return {"conclusion_ok": says_beyond == (int(window["days"]) > int(window["limit"])),
            "days_ok": all(n == int(window["days"]) for n in stated)}


def evaluate_item(pred: str, item: Dict) -> Dict:
    cov = keypoint_coverage(pred, item.get("keypoints", []))
    forb = forbidden_hit(pred, item.get("forbidden", []))
    rep = is_repetitive(pred)
    trans = mentions_transfer(pred)
    # 关键点覆盖至少三分之二
    need = max(1, math.ceil(len(item.get("keypoints", [])) * 2 / 3))
    hits = round(cov * len(item.get("keypoints", [])))
    
    # 转人工
    if item.get("transfer"):
        accurate = trans and not rep # 提到转人工且不复读
        resolved = False # 未自动解决
    else:
        # 命中组数 >= 最低要求 and not 命中禁止表述 and not 复读
        accurate = (hits >= need) and not forb and not rep
        resolved = accurate and not trans # accurate and not 提到转人工
    extra = {}
    if item.get("window"):
        extra = window_check(pred, item["window"])
        accurate = accurate and extra["conclusion_ok"] and extra["days_ok"]
        resolved = resolved and accurate
    return {
        **extra,
        "coverage": round(cov, 4),
        "forbidden": forb,
        "repetitive": rep,
        "transfer": trans,
        "accurate": accurate,
        "resolved": resolved,
        "satisfaction": satisfaction_proxy(pred, item, cov, rep, forb),
        "length": len(pred),
    }


def aggregate(results: List[Dict], items: List[Dict]) -> Dict:
    def _agg(rs):
        n = max(1, len(rs))
        return {
            "n": len(rs), # 样本数量
            "accuracy": round(sum(r["accurate"] for r in rs) / n, 4), # 准确回答数 ÷ 全部样本数
            "auto_resolve_rate": round(sum(r["resolved"] for r in rs) / n, 4), # 自动解决数 ÷ 全部样本数
            "satisfaction": round(sum(r["satisfaction"] for r in rs) / n, 3), # 单题满意度代理分或 judge 分的平均值
            "repetition_rate": round(sum(r["repetitive"] for r in rs) / n, 4), # 被判复读的回答数 ÷ 全部样本数
            "forbidden_rate": round(sum(r["forbidden"] for r in rs) / n, 4), # 命中禁止表述的回答数 ÷ 全部样本数
            "transfer_rate": round(sum(r["transfer"] for r in rs) / n, 4), # 提到转人工的回答数 ÷ 全部样本数
            "avg_len": round(sum(r["length"] for r in rs) / n, 1), # 回答字符数平均值
        }

    by_domain = defaultdict(list)
    by_subset = defaultdict(list)
    for r, it in zip(results, items):
        by_domain[it.get("domain", "unk")].append(r)
        by_subset[it.get("subset", "normal")].append(r)
    return {
        "overall": _agg(results), # 整个测试集的表现
        "by_domain": {k: _agg(v) for k, v in sorted(by_domain.items())}, # 物流、退换货、投诉等业务分别表现如何
        "by_subset": {k: _agg(v) for k, v in sorted(by_subset.items())}, # 普通题、超期、多轮追问、变卦、升级转人工等题型表现
    }


JUDGE_PROMPT = """你是电商客服质检员。请根据【参考答案要点】对【客服回复】打分（1-5分）：
5=政策准确、给出明确操作路径、语气得体；4=基本准确有小瑕疵；3=部分正确或含糊；2=明显错误或答非所问；1=错误政策/复读/敷衍。
只输出一个数字。
【用户问题】{q}
【参考答案要点】{ref}
【客服回复】{pred}"""


def llm_judge(client, model: str, q: str, ref: str, pred: str) -> Optional[float]:
    """Optional LLM-as-judge with an OpenAI-compatible client."""
    try:
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=4,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, ref=ref, pred=pred)}],
        )
        m = re.search(r"[1-5]", r.choices[0].message.content or "")
        return float(m.group()) if m else None
    except Exception as e:  # pragma: no cover
        print("[judge] error:", e)
        return None
