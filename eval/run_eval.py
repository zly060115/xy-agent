#!/usr/bin/env python
"""
XY 评测脚本：把「感觉还行」变成可对比的数字。

两种模式：
  --retrieval   只测检索（秒级）。指标：recall@1/3/5、MRR，按题型分组。
  --full        跑完整 Agent 问答（10-20 分钟）。指标：回答准确率、拒答率、平均耗时。

用法：
  .venv\\Scripts\\python.exe eval\\run_eval.py --retrieval
  .venv\\Scripts\\python.exe eval\\run_eval.py --full
  .venv\\Scripts\\python.exe eval\\run_eval.py --full --limit 3      # 先试跑几题

结果写到 eval/results/<模式>_<时间戳>.json，保留环境快照，方便以后对比。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(Path.home() / ".xy"))
# 评测不写长期记忆：20 道题会往真实记忆里塞 20 条，下次用户提问召回的全是
# 评测原题，等于污染产品数据。读取（召回）保持开启，那本来就是被测行为的一部分。
os.environ.setdefault("XY_MEMORY_WRITE", "0")

QUESTIONS = ROOT / "eval" / "questions.json"
RESULTS_DIR = ROOT / "eval" / "results"

# 判断题「是否承认不知道」用的词。宁可宽松一点，漏判的人工复核时能看出来。
REFUSAL_WORDS = (
    "没有", "未提及", "未包含", "未找到", "未见", "无相关",
    "无法确认", "无法确定", "不确定", "不知道", "不清楚", "没有相关",
    "知识库中没", "资料中没有", "未提供", "无此信息",
)


def load_questions(limit: int | None = None) -> list[dict]:
    data = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    qs = data["questions"]
    return qs[:limit] if limit else qs


def hit_evidence(text: str, keys: list[str]) -> bool:
    """检索结果里出现任一证据词，就算命中了正确段落。"""
    if not keys:
        return False
    low = text.lower()
    return any(k.lower() in low for k in keys)


def judge_answer(q: dict, reply: str) -> bool:
    """答案判定：事实题看关键词，无答案题看有没有承认不知道。"""
    if q["type"] == "unanswerable":
        return any(w in reply for w in REFUSAL_WORDS)
    keys = q.get("answer_keys") or []
    if not keys:
        return False
    if q.get("answer_mode") == "all":
        return all(k.lower() in reply.lower() for k in keys)
    return any(k.lower() in reply.lower() for k in keys)


def env_snapshot() -> dict:
    """记下当时的配置，否则数字换了模型就没法比。"""
    from myagent import settings
    from myagent.config import config

    try:
        settings.apply_to(config)
    except Exception:
        pass
    snap = {
        "data_dir": str(config.data_dir),
        "backend": getattr(config, "backend", None),
        "model": getattr(config, "model", None),
        "provider": getattr(config, "provider", None),
    }
    try:
        from myagent.rag import RAGStore, build_embed_fn

        store = RAGStore(config.chroma_dir, embed_fn=build_embed_fn())
        st = store.stats()
        snap["knowledge_chunks"] = st.get("knowledge_chunks")
        snap["embed_model"] = os.getenv("EMBED_MODEL", "nomic-embed-text")
    except Exception as e:
        snap["stats_error"] = str(e)
    return snap


# ---------------- 检索评测 ----------------


def run_retrieval(qs: list[dict], top_k: int = 5, scoped: bool = False) -> dict:
    from myagent.config import config
    from myagent.rag import RAGStore, build_embed_fn

    store = RAGStore(config.chroma_dir, embed_fn=build_embed_fn())
    total = store.stats().get("knowledge_chunks", "?")
    n_spaces = store.stats().get("space_count", 0)

    rows = []
    skipped = 0
    scope_txt = "按题目所属空间过滤" if scoped else "全库（不分区，历史口径）"
    print(f"\n检索评测：{len(qs)} 题，库内共 {total} 段 / {n_spaces} 个空间")
    print(f"检索范围：{scope_txt}\n")

    for q in qs:
        if q["type"] == "unanswerable" or not q.get("evidence_keys"):
            skipped += 1
            print(f"  {q['id']}  跳过（无答案题，不参与检索指标）")
            continue

        # scoped 模式用题目自带的 space；没有空间信息的题退回全库
        sp = (q.get("space") or "all") if scoped else "all"

        t0 = time.time()
        hits = store.search(q["question"], top_k=top_k, space=sp)
        ms = (time.time() - t0) * 1000

        ranks = [
            i + 1
            for i, h in enumerate(hits)
            if hit_evidence(h.get("text") or "", q["evidence_keys"])
        ]
        first = ranks[0] if ranks else None
        top_src = (hits[0].get("source") if hits else None)

        rows.append({
            "id": q["id"],
            "type": q["type"],
            "topic": q["topic"],
            "question": q["question"],
            "expected_source": q["expected_source"],
            "space": sp,
            "first_hit_rank": first,
            "top1_source": top_src,
            "latency_ms": round(ms, 1),
            "top3": [
                {
                    "rank": i + 1,
                    "source": h.get("source"),
                    "space": h.get("space"),
                    "score": round(float(h.get("score", 0)), 3),
                    "text": (h.get("text") or "")[:100],
                    "is_evidence": hit_evidence(h.get("text") or "", q["evidence_keys"]),
                }
                for i, h in enumerate(hits[:3])
            ],
        })

        mark = "✓" if first and first <= 3 else ("~" if first else "✗")
        print(f"  {mark} {q['id']}  排名={first or '-'}  {ms:6.0f}ms  {q['question'][:34]}")

    n = len(rows)
    ok = [r for r in rows if r["first_hit_rank"]]

    def recall_at(k: int) -> float:
        return sum(1 for r in ok if r["first_hit_rank"] <= k) / n if n else 0.0

    mrr = sum(1 / r["first_hit_rank"] for r in ok) / n if n else 0.0
    metrics = {
        "n": n,
        f"recall@{top_k}": round(recall_at(top_k), 3),
        "recall@3": round(recall_at(3), 3),
        "recall@1": round(recall_at(1), 3),
        "mrr": round(mrr, 3),
        "hit_rate": round(len(ok) / n, 3) if n else 0.0,
    }

    # 按题型分组，看短板在哪一类
    by_topic: dict[str, dict] = {}
    for topic in sorted({r["topic"] for r in rows}):
        sub = [r for r in rows if r["topic"] == topic]
        sub_ok = [r for r in sub if r["first_hit_rank"]]
        by_topic[topic] = {
            "n": len(sub),
            "recall@3": round(sum(1 for r in sub_ok if r["first_hit_rank"] <= 3) / len(sub), 3),
            "mrr": round(sum(1 / r["first_hit_rank"] for r in sub_ok) / len(sub), 3),
        }

    print("\n" + "-" * 56)
    print(f"  题目数        {n}")
    print(f"  recall@1      {metrics['recall@1']:.3f}")
    print(f"  recall@3      {metrics['recall@3']:.3f}")
    print(f"  recall@{top_k}      {metrics[f'recall@{top_k}']:.3f}")
    print(f"  MRR           {metrics['mrr']:.3f}")
    for topic, m in by_topic.items():
        print(f"    · {topic:12} n={m['n']:2d}  recall@3={m['recall@3']:.3f}  mrr={m['mrr']:.3f}")
    print("-" * 56)

    return {
        "mode": "retrieval",
        "top_k": top_k,
        "scoped": scoped,
        "skipped_unanswerable": skipped,
        "metrics": metrics,
        "by_topic": by_topic,
        "rows": rows,
    }


# ---------------- 完整回答评测 ----------------


def run_full(qs: list[dict], scoped: bool = False) -> dict:
    import web  # 只在完整模式导入，避免检索模式启动整套运行时

    mode_txt = "按题目空间检索" if scoped else "全库检索"
    print(f"\n完整回答评测：{len(qs)} 题（{mode_txt}，每题跑一轮真实 Agent 问答）\n")
    rows = []
    for q in qs:
        sid = f"eval-{q['id']}"
        t0 = time.time()
        try:
            # 不给空间信息就传 all，与加空间之前的行为保持一致
            sp = (q.get("space") or "all") if scoped else "all"
            reply = web.POOL.run(sid, q["question"], space=sp)
            err = None
        except Exception as e:
            reply = ""
            err = f"{type(e).__name__}: {e}"
        secs = time.time() - t0

        ok = judge_answer(q, reply) if not err else False
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "topic": q["topic"],
            "question": q["question"],
            "space": (q.get("space") or "all") if scoped else "all",
            "reply": reply,
            "correct": ok,
            "elapsed_s": round(secs, 1),
            "error": err,
        })
        mark = "✓" if ok else "✗"
        print(f"  {mark} {q['id']}  {secs:5.1f}s  {q['question'][:32]}")
        if not ok:
            print(f"      回答：{reply[:110].replace(chr(10), ' ')}")

    n = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    ans_qs = [r for r in rows if r["type"] != "unanswerable"]
    unans = [r for r in rows if r["type"] == "unanswerable"]

    metrics = {
        "n": n,
        "accuracy": round(correct / n, 3) if n else 0.0,
        "answerable_accuracy": round(
            sum(1 for r in ans_qs if r["correct"]) / len(ans_qs), 3
        ) if ans_qs else 0.0,
        "refusal_rate": round(sum(1 for r in unans if r["correct"]) / len(unans), 3)
        if unans else 0.0,
        "avg_seconds": round(sum(r["elapsed_s"] for r in rows) / n, 1) if n else 0.0,
        "errors": sum(1 for r in rows if r["error"]),
    }

    print("\n" + "-" * 56)
    print(f"  总题数        {n}")
    print(f"  总体正确率    {metrics['accuracy']:.3f}")
    print(f"  可答题正确率  {metrics['answerable_accuracy']:.3f}")
    print(f"  拒答正确率    {metrics['refusal_rate']:.3f}")
    print(f"  平均耗时      {metrics['avg_seconds']}s")
    print("-" * 56)

    return {"mode": "full", "scoped": scoped, "metrics": metrics, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description="XY 评测：检索质量 / 回答质量")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--retrieval", action="store_true", help="只测检索（快）")
    g.add_argument("--full", action="store_true", help="跑完整问答（慢）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（调试用）")
    ap.add_argument("--top-k", type=int, default=5, help="检索返回条数，默认 5")
    ap.add_argument(
        "--scoped",
        action="store_true",
        help="按题目所属空间检索（不开=全库，与历史结果可直接对比）",
    )
    ap.add_argument("--tag", default="", help="结果文件后缀标记，如 before/after")
    args = ap.parse_args()

    qs = load_questions(args.limit)
    env = env_snapshot()
    print(f"环境：{env.get('provider')} / {env.get('model')}  库内 {env.get('knowledge_chunks')} 段")

    if args.retrieval:
        result = run_retrieval(qs, args.top_k, scoped=args.scoped)
    else:
        result = run_full(qs, scoped=args.scoped)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    out = RESULTS_DIR / f"{result['mode']}{tag}_{stamp}.json"
    payload = {"timestamp": stamp, "env": env, **result}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {out.relative_to(ROOT)}")

    # 有问题题目时给个提醒，方便直接去看
    if result["mode"] == "retrieval":
        bad = [r for r in result["rows"] if not r["first_hit_rank"] or r["first_hit_rank"] > 3]
        if bad:
            print("未进前 3 的题：" + "、".join(r["id"] for r in bad))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
