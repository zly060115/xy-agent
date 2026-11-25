"""
权重实验：不动数据、不改代码，只看「向量」与「关键词」两个信号各自有多少用。

做法：对每题全量召回（31 段全部），分别按不同权重排序，计算 recall@k 与 MRR。
如果纯向量的排序接近随机，说明瓶颈在 embedding，调权重救不回来。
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

qs = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
qs = [q for q in qs if q["type"] != "unanswerable" and q.get("evidence_keys")]

store = RAGStore(config.chroma_dir, embed_fn=build_embed_fn())
coll = store.files
total = coll.count()

# 一次性把 31 段的 embedding 取出来，避免每题重算
all_data = coll.get()
docs = all_data["documents"]
metas = all_data["metadatas"]

print(f"库内 {total} 段，评测 {len(qs)} 题（全量召回，排序精确）\n")

WEIGHTS = [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.0, 1.0)]

# 每题先取向量距离
per_q = []
for q in qs:
    emb = build_embed_fn()([q["question"]])
    res = coll.query(query_embeddings=emb, n_results=total)
    d_docs = res["documents"][0]
    d_dists = res["distances"][0]
    grams = _query_grams(q["question"])

    cands = []
    for doc, dist in zip(d_docs, d_dists):
        if not isinstance(doc, str) or not doc.strip():
            continue
        cands.append({
            "text": doc,
            "vec": 1 - dist,
            "kw": _coverage(grams, doc),
            "is_evidence": any(k.lower() in doc.lower() for k in q["evidence_keys"]),
        })
    per_q.append((q["id"], cands))

print(f"{'权重 (vec/kw)':>16} | {'recall@1':>9} {'recall@3':>9} {'recall@5':>9} {'MRR':>7}")
print("-" * 60)

best = None
for w_vec, w_kw in WEIGHTS:
    r1 = r3 = r5 = 0
    rr = 0.0
    for qid, cands in per_q:
        ranked = sorted(cands, key=lambda c: -(w_vec * c["vec"] + w_kw * c["kw"]))
        ranks = [i + 1 for i, c in enumerate(ranked) if c["is_evidence"]]
        first = ranks[0] if ranks else None
        if first:
            rr += 1 / first
            if first <= 1:
                r1 += 1
            if first <= 3:
                r3 += 1
            if first <= 5:
                r5 += 1
    n = len(per_q)
    row = (r1 / n, r3 / n, r5 / n, rr / n)
    label = f"{w_vec:.1f} / {w_kw:.1f}"
    star = ""
    if best is None or row[1] > best[1]:
        best, star = row, "  ←"
    print(f"{label:>16} | {row[0]:9.3f} {row[1]:9.3f} {row[2]:9.3f} {row[3]:7.3f}{star}")

# 天花板：如果两个信号完美，正确段是否至少能被召回（前 k 名内出现）
print("\n诊断：正确段在两个信号下的排名分布")
for qid, cands in per_q:
    by_vec = sorted(cands, key=lambda c: -c["vec"])
    by_kw = sorted(cands, key=lambda c: -c["kw"])
    rv = next((i + 1 for i, c in enumerate(by_vec) if c["is_evidence"]), None)
    rk = next((i + 1 for i, c in enumerate(by_kw) if c["is_evidence"]), None)
    flag = "" if (rv and rv <= 3) or (rk and rk <= 3) else "   <-- 两个信号都救不了"
    print(f"  {qid}  向量排名={rv or '-':>3}   关键词排名={rk or '-':>3}{flag}")
