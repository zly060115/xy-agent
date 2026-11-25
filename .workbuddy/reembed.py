"""
把现有知识库与记忆库用新 embedding 模型重新写入独立的 collection。

不重新解析原文件：直接读旧库里的文本，避免"原件已经找不到"的风险
（docx 原件还留在旧的 ~/.xiaoman/uploads 路径下）。

两个库都要搬：记忆库如果留在旧库、查询却用新模型算的向量，
维度对不上会直接抛异常（是报错，不是"检索不准"）。

用法：
  EMBED_MODEL=bge-m3 .venv\\Scripts\\python.exe .workbuddy/reembed.py
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", str(Path.home() / ".xy"))

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402

from myagent.config import config  # noqa: E402
from myagent.rag import (  # noqa: E402
    COLLECTION_FILES,
    COLLECTION_MEMORY,
    build_embed_fn,
    files_collection_name,
    memory_collection_name,
)

model = os.getenv("EMBED_MODEL", "nomic-embed-text")
pairs = [
    (COLLECTION_FILES, files_collection_name()),
    (COLLECTION_MEMORY, memory_collection_name()),
]

if all(src == dst for src, dst in pairs):
    print(f"当前 EMBED_MODEL={model} 指向默认库，无需重嵌入")
    raise SystemExit(0)

client = chromadb.PersistentClient(
    path=str(config.chroma_dir),
    settings=Settings(anonymized_telemetry=False, allow_reset=True),
)
embed = build_embed_fn()

for src_name, dst_name in pairs:
    try:
        src = client.get_collection(src_name)
    except Exception as e:
        print(f"跳过 {src_name}：{type(e).__name__} {e}")
        continue

    data = src.get()
    docs, metas, ids = data["documents"], data["metadatas"], data["ids"]
    # 脏记录（文本为 None / 空串）直接跳过，别把坏数据搬进新库
    valid = [
        (i, d, m)
        for i, d, m in zip(ids, docs, metas)
        if isinstance(d, str) and d.strip()
    ]
    print(f"\n{src_name}: {len(docs)} 条 -> 有效 {len(valid)} 条")
    if not valid:
        continue

    t0 = time.time()
    vectors = []
    for n, (_, d, _) in enumerate(valid, 1):
        vectors.append(embed([d])[0])
        if n % 20 == 0:
            print(f"  已向量化 {n}/{len(valid)}")
    print(f"  维度 {len(vectors[0])}，耗时 {time.time() - t0:.1f}s")

    dst = client.get_or_create_collection(
        name=dst_name, metadata={"hnsw:space": "cosine"}
    )
    dst.upsert(
        ids=[i for i, _, _ in valid],
        documents=[d for _, d, _ in valid],
        metadatas=[m for _, _, m in valid],
        embeddings=vectors,
    )
    print(f"  写入 {dst_name}：现有 {dst.count()} 条")
