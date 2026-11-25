"""
口语化对照实验：检验「关键词强、向量弱」这个结论是不是被我的问法带偏了。

上一轮题目大量沿用原文用词（问「稼动率」，文档里也叫「稼动率」），
字面重合高，天然利好关键词匹配。真实用户会问「产线忙不忙」。
这里给 8 道题各配一个口语化变体，看两个信号在换问法后的表现。
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(Path.home() / ".xy"))

from myagent.config import config  # noqa: E402
from myagent.rag import RAGStore, build_embed_fn, _coverage, _query_grams  # noqa: E402

# (原题 id, 口语化问法, 证据词)
PARAPHRASES = [
    ("Q16", "上季度我们产品质量怎么样，良品比例高吗？", ["97.6"]),
    ("Q18", "产线平时忙不忙，返工多不多？", ["91%", "29"]),
    ("Q10", "这个项目要花多少钱？", ["600"]),
    ("Q14", "做实验用的那台电脑什么配置？", ["i9-14900HX", "32GB"]),
    ("Q12", "你们是用什么技术做的这套东西？", ["C#/.NET", "llama.cpp"]),
    ("Q09", "那个模型跑起来速度有多少？", ["15.24"]),
    ("Q05", "Agent 干活的时候是怎么循环的？", ["规划 → 执行 → 观察 → 再规划"]),
    ("Q15", "这项目是哪个学校搞的？", ["南京理工大学紫金学院"]),
]

store = RAGStore(config.chroma_dir, embed_fn=build_embed_fn())
coll = store.files
total = coll.count()

print(f"口语化对照：{len(PARAPHRASES)} 题，全量召回 {total} 段\n")

WEIGHTS = [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.0, 1.0)]
stats = {w: {"r1": 0, "r3": 0} for w in WEIGHTS}
rows = []

for qid, question, keys in PARAPHRASES:
    emb = build_embed_fn()([question])
    res = coll.query(query_embeddings=emb, n_results=total)
    d_docs = res["documents"][0]
    d_dists = res["distances"][0]
    grams = _query_grams(question)

    cands = []
    for doc, dist in zip(d_docs, d_dists):
        if not isinstance(doc, str) or not doc.strip():
            continue
        cands.append({
            "vec": 1 - dist,
            "kw": _coverage(grams, doc),
            "is_evidence": any(k.lower() in doc.lower() for k in keys),
        })

    line = {"id": qid, "q": question}
    for w in WEIGHTS:
        ranked = sorted(cands, key=lambda c: -(w[0] * c["vec"] + w[1] * c["kw"]))
        ranks = [i + 1 for i, c in enumerate(ranked) if c["is_evidence"]]
        first = ranks[0] if ranks else None
        if first and first <= 1:
            stats[w]["r1"] += 1
        if first and first <= 3:
            stats[w]["r3"] += 1
        line[w] = first
    rows.append(line)
    print(f"  {qid}  向量={str(line[(1.0,0.0)]):>3}  当前={str(line[(0.7,0.3)]):>3}  "
          f"均衡={str(line[(0.5,0.5)]):>3}  纯词={str(line[(0.0,1.0)]):>3}   {question[:24]}")

n = len(PARAPHRASES)
print(f"\n{'权重 (vec/kw)':>16} | {'recall@1':>9} {'recall@3':>9}")
print("-" * 40)
for w in WEIGHTS:
    print(f"{f'{w[0]:.1f} / {w[1]:.1f}':>16} | {stats[w]['r1']/n:9.3f} {stats[w]['r3']/n:9.3f}")

# 输出 JSON 供报告引用
out = ROOT / ".workbuddy" / "paraphrase_result.json"
out.write_text(json.dumps({"n": n, "rows": [{"id": r["id"], "q": r["q"],
                                             "vec_rank": r[(1.0, 0.0)], "cur_rank": r[(0.7, 0.3)],
                                             "even_rank": r[(0.5, 0.5)], "kw_rank": r[(0.0, 1.0)]}
                                            for r in rows]}, ensure_ascii=False, indent=1),
                encoding="utf-8")
