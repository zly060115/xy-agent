"""
RAG 检索模块 - 基于本地 ChromaDB

设计约束（务必保持）：
1. 数据全部持久化在本地 chroma_db 目录，不外传
2. 双向量库结构：files（文件知识库） / memory（对话记忆库）互不干扰
3. 所有入库操作都是幂等的：同一文件重复入库不会产生重复片段
4. 知识库按空间（space）分区，检索默认只查当前空间——见 myagent/space.py
"""

import os
import re
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import space as space_mod
from .config import config

DB_DIR = config.chroma_dir

# 双库结构：两个独立的 collection，互不覆盖
COLLECTION_FILES = "knowledge_files"    # 文件解析入库
COLLECTION_MEMORY = "chat_memory"       # 对话历史记忆


def files_collection_name() -> str:
    """知识库 / 记忆库 collection 跟着 embedding 模型走。

    不同模型的向量维度不同（nomic-embed-text 768 维、bge-m3 1024 维），
    混在同一个 collection 里 Chroma 会直接报维度不匹配。所以换模型就换库，
    旧库原样保留，ENV 去掉 EMBED_MODEL 就能切回去，不存在不可逆操作。

    两个库必须一起切：记忆库如果留在旧库、查询却用新模型算的向量，
    维度对不上会直接抛异常（不是"检索不准"，是报错）。
    """
    return _scoped_name(COLLECTION_FILES)


def memory_collection_name() -> str:
    return _scoped_name(COLLECTION_MEMORY)


def _scoped_name(base: str) -> str:
    model = (os.getenv("EMBED_MODEL") or "nomic-embed-text").strip()
    if model in ("", "nomic-embed-text"):
        return base  # 默认路径保持原名，老数据零迁移
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", model).strip("_")[:40]
    return f"{base}__{safe}"

# Markdown 标题行，用于给切片打"章节归属"
HEAD_LINE = re.compile(r"^(#{1,6})\s+(.+)$")


class RAGStore:
    def __init__(self, persist_dir: str | Path = DB_DIR, embed_fn=None):
        """
        embed_fn: 把 list[str] 转成 list[list[float]] 的函数。
                  默认为空时会用 Chroma 自带的默认嵌入（需联网下载模型）。
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
        )
        self.embed_fn = embed_fn

        # 两个库分别拿，不重置、不清空，保证旧数据安全
        self.files = self.client.get_or_create_collection(
            name=files_collection_name(), metadata={"hnsw:space": "cosine"}
        )
        self.memory = self.client.get_or_create_collection(
            name=memory_collection_name(), metadata={"hnsw:space": "cosine"}
        )

        # 加空间功能之前入库的片段没有 space 字段，按空间过滤会整批查不到。
        # 这里启动时补一次（幂等，没有旧数据就什么都不做）。
        self.migrate_spaces()

    # ---------- 切分 ----------

    @staticmethod
    def _split_para(para: str, chunk_size: int, overlap: int) -> list[str]:
        """单个段落切分：太长的按句子拆，单句仍超长才硬切"""
        if len(para) <= chunk_size:
            return [para]

        out: list[str] = []
        sentences = re.split(r"(?<=[。！？.!?])\s*", para)
        buf = ""
        for s in sentences:
            if len(buf) + len(s) <= chunk_size:
                buf += s
            else:
                if buf:
                    out.append(buf.strip())
                # 单句仍超长 → 硬切
                while len(s) > chunk_size:
                    out.append(s[:chunk_size])
                    s = s[chunk_size - overlap :]
                buf = s
        if buf.strip():
            out.append(buf.strip())
        return out

    @classmethod
    def split_text(cls, text: str, chunk_size: int = 600, overlap: int = 0) -> list[str]:
        """按章节累积切分：小段落合并到接近 chunk_size，遇到新章节才断开

        两个要点：
        1. **合并小段**：一个段落一段会产生大量"只有标题没有正文"的碎片，
           这种片段 embedding 几乎没信息量，检索时却会挤掉真正有用的内容。
        2. **带章节归属**：按段落切会把「### 5. Temperature」和它所属的
           「## 基础 6 件套」拆开，问"基础六件套有哪些"就检索不到。
           给每段加一行"（所属：章节名）"，语义不再依赖相邻片段。
        纯文本文档没有 ## 标题，不加前缀，切分行为与原来一致。
        """
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            return []

        raw: list[tuple[str, str]] = []  # (片段内容, 所属章节)
        buf = ""
        topic = ""  # 最近的二级标题
        has_body = False  # 缓冲区里除了标题行，有没有真正的正文

        def flush():
            nonlocal buf, has_body
            if buf.strip():
                raw.append((buf.strip(), topic))
            buf = ""
            has_body = False

        for para in (p.strip() for p in text.split("\n\n")):
            if not para:
                continue

            head = HEAD_LINE.match(para.split("\n", 1)[0])
            new_topic = None
            if head and len(head.group(1)) <= 2:
                # 去掉标题里的括注，避免前缀里出现嵌套括号「（所属：A（B））」
                new_topic = re.sub(r"[（(][^）)]*[）)]", "", head.group(2)).strip()

            # 单段就超长：先冲掉缓冲，再按句子拆
            if len(para) > chunk_size:
                flush()
                cur = new_topic or topic
                for piece in cls._split_para(para, chunk_size, overlap):
                    raw.append((piece, cur))
                continue

            # 遇到标题就断开：让"标题 + 它的正文"落在一起，不产生只有标题的空壳。
            # 但缓冲区里只有标题、还没有正文时不断开，否则「## 基础 6 件套」
            # 会单独成段，问"六件套有哪些"检索不到下面 6 个条目
            if buf and (len(buf) + len(para) + 2 > chunk_size or (head and has_body)):
                flush()

            if new_topic is not None:
                topic = new_topic
            buf = f"{buf}\n\n{para}" if buf else para
            if not head:
                has_body = True

        flush()

        chunks: list[str] = []
        for piece, topic in raw:
            # 本段已提到该章节名就不重复；太长的不加，避免超上限
            # （标题开头的段落也加：否则「### 5. Temperature」这一段完全不含
            #   「基础 6 件套」字样，问"六件套有哪些"检索不到它）
            if (
                topic
                and topic not in piece
                and len(piece) + len(topic) + 6 <= chunk_size
            ):
                piece = f"（所属：{topic}）\n{piece}"
            chunks.append(piece)

        # 加重叠，保留上下文连续性
        if overlap > 0 and len(chunks) > 1:
            merged = []
            for i, c in enumerate(chunks):
                if i == 0:
                    merged.append(c)
                else:
                    prev_tail = chunks[i - 1][-overlap:]
                    # 补换行：不补的话上段结尾会和本段开头粘成一行，
                    # 标题和数据标签会被拼坏（"## 基础 6 件套### 1. LLM"）
                    merged.append(prev_tail + "\n" + c)
            chunks = merged

        return chunks

    # ---------- 入库 ----------

    def add_file_chunks(
        self,
        file_path: str,
        chunks: list[str],
        source_name: str | None = None,
        space: str | None = None,
    ) -> int:
        """把一个文件的切片写入知识库。返回实际写入条数

        space 为空时归入当前空间（界面上选中的那个），不是"默认空间"——
        用户正在「开题报告」空间里上传文档，这份文档就该落在那个空间，
        否则他传完立刻提问还是查不到，会以为入库失败了。
        """
        if not chunks:
            return 0

        source = source_name or Path(file_path).name
        sp = space_mod.normalize(space or space_mod.current())
        # 只删同一空间内的同名来源：两个项目都有「报告.docx」是常见情况，
        # 按全库删会把另一个项目的数据一起清掉
        self.delete_by_source(source, space=sp)

        # id 里带空间：同名文件存到不同空间不会互相覆盖
        ids = [f"{sp}/{source}::{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "source": source,
                "path": str(file_path),
                "chunk_index": i,
                "space": sp,
            }
            for i in range(len(chunks))
        ]

        kwargs = {"ids": ids, "documents": chunks, "metadatas": metadatas}
        if self.embed_fn:
            kwargs["embeddings"] = self.embed_fn(chunks)

        self.files.add(**kwargs)
        return len(chunks)

    def delete_by_source(self, source: str, space: str | None = None) -> int:
        """删除某个来源的所有切片。

        space 为空 = 删掉所有空间里的同名来源（历史行为，保留给清理用）；
        传了 space 就只动那个空间。
        """
        where: dict = {"source": source}
        if space:
            where = {"$and": [{"source": source}, {"space": space}]}
        existing = self.files.get(where=where)
        if existing and existing.get("ids"):
            self.files.delete(ids=existing["ids"])
            return len(existing["ids"])
        return 0

    # ---------- 空间管理 ----------

    def migrate_spaces(self) -> int:
        """给没有 space 字段的老片段补上默认空间。返回补了几条。

        为什么必须补：Chroma 的 where 过滤对"字段不存在"的记录一律不命中，
        不补的话升级后老文档全部查不到，看起来像"知识库被清空了"。
        """
        try:
            got = self.files.get(include=["metadatas"])
        except Exception:
            return 0

        ids = got.get("ids") or []
        metas = got.get("metadatas") or []
        fix_ids: list[str] = []
        fix_metas: list[dict] = []
        for i, cid in enumerate(ids):
            meta = dict(metas[i] or {}) if i < len(metas) else {}
            if meta.get("space"):
                continue
            meta["space"] = space_mod.DEFAULT_SPACE
            fix_ids.append(cid)
            fix_metas.append(meta)

        if not fix_ids:
            return 0
        self.files.update(ids=fix_ids, metadatas=fix_metas)
        return len(fix_ids)

    def spaces(self) -> list[dict]:
        """列出所有空间及各自的片段数、来源文件数。

        按片段数倒序：界面上最常用的空间应该排在最前面。
        """
        try:
            got = self.files.get(include=["metadatas"])
        except Exception:
            return []

        bucket: dict[str, set[str]] = {}
        counts: dict[str, int] = {}
        for meta in got.get("metadatas") or []:
            meta = meta or {}
            sp = space_mod.normalize(meta.get("space"))
            counts[sp] = counts.get(sp, 0) + 1
            bucket.setdefault(sp, set()).add(meta.get("source", "?"))

        out = [
            {
                "name": sp,
                "label": space_mod.label(sp),
                "chunks": n,
                "sources": len(bucket.get(sp) or ()),
                "files": sorted(s for s in (bucket.get(sp) or ()) if s),
            }
            for sp, n in counts.items()
        ]
        out.sort(key=lambda d: (-d["chunks"], d["name"]))
        return out

    def space_sources(self, space: str) -> list[str]:
        """某个空间里有哪些文件（用于界面展示与删除前确认）。"""
        sp = space_mod.normalize(space)
        got = self.files.get(where={"space": sp}, include=["metadatas"])
        seen = {(m or {}).get("source", "?") for m in (got.get("metadatas") or [])}
        return sorted(s for s in seen if s)

    def rename_space(self, old: str, new: str) -> int:
        """重命名空间，返回改动的片段数。

        重命名要连 id 一起改：id 里带空间名，只改 metadata 的话，
        下次同名文件入库会按新 id 写、而旧 id 还留着，出现两份。
        """
        old_n = space_mod.normalize(old)
        new_n = space_mod.normalize(new)
        if old_n == new_n:
            return 0
        if old_n == space_mod.DEFAULT_SPACE:
            raise ValueError("默认空间不能重命名，它是历史数据的归属地")

        got = self.files.get(where={"space": old_n}, include=["metadatas", "documents"])
        ids = got.get("ids") or []
        if not ids:
            return 0

        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        new_metas, new_ids, new_docs, old_ids = [], [], [], []
        for i, cid in enumerate(ids):
            meta = dict(metas[i] or {}) if i < len(metas) else {}
            doc = docs[i] if i < len(docs) else None
            # 空文本的脏记录直接跳过：迁移它没有意义，
            # 而且 embed_fn 遇到 None 会抛异常，让整个重命名失败
            if not isinstance(doc, str) or not doc.strip():
                continue
            source = meta.get("source", "?")
            idx = meta.get("chunk_index", i)
            meta["space"] = new_n
            new_metas.append(meta)
            new_ids.append(f"{new_n}/{source}::{idx}")
            new_docs.append(doc)
            old_ids.append(cid)

        if not new_ids:
            return 0

        # 先写新记录再删旧的：中途失败最多留一份重复，不会丢数据
        add_kwargs = {"ids": new_ids, "documents": new_docs, "metadatas": new_metas}
        if self.embed_fn:
            add_kwargs["embeddings"] = self.embed_fn(new_docs)
        self.files.add(**add_kwargs)
        self.files.delete(ids=old_ids)
        return len(new_ids)

    def move_source(self, source: str, target_space: str) -> int:
        """把某个来源（文件）的切片整体挪到另一个空间。返回移动条数。

        升级到空间模型后需要它：老数据全落在默认空间里，
        得按来源重新分派，否则按空间过滤时仍然只能查到"通用"。
        """
        sp = space_mod.normalize(target_space)
        got = self.files.get(where={"source": source}, include=["metadatas", "documents"])
        ids = got.get("ids") or []
        if not ids:
            return 0

        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        new_ids, new_metas, new_docs, old_ids = [], [], [], []
        for i, cid in enumerate(ids):
            meta = dict(metas[i] or {}) if i < len(metas) else {}
            doc = docs[i] if i < len(docs) else None
            if not isinstance(doc, str) or not doc.strip():
                continue
            if meta.get("space") == sp:
                continue  # 已经在目标空间，不用动
            idx = meta.get("chunk_index", i)
            meta["space"] = sp
            new_ids.append(f"{sp}/{source}::{idx}")
            new_metas.append(meta)
            new_docs.append(doc)
            old_ids.append(cid)

        if not new_ids:
            return 0
        add_kwargs = {"ids": new_ids, "documents": new_docs, "metadatas": new_metas}
        if self.embed_fn:
            add_kwargs["embeddings"] = self.embed_fn(new_docs)
        self.files.add(**add_kwargs)
        self.files.delete(ids=old_ids)
        return len(new_ids)

    def delete_space(self, space: str) -> int:
        """删除一个空间下的全部片段，返回删除条数。"""
        sp = space_mod.normalize(space)
        got = self.files.get(where={"space": sp})
        ids = got.get("ids") or []
        if ids:
            self.files.delete(ids=ids)
        return len(ids)

    # ---------- 检索 ----------

    _UNSET = object()

    def search(
        self,
        query: str,
        top_k: int = 4,
        collection: str = "files",
        space: str | None | object = _UNSET,
    ) -> list[dict]:
        """检索最相关的片段（向量召回 + 关键词重排）

        只用向量的话，中文短问句的相似度全挤在 0.65~0.75 之间，
        分不出重点（实测问"基础六件套是哪六样"，正确的段落排在第 4 名开外）。
        所以先多召回一些，再用"问句里的词有没有出现在片段里"重排。

        space 语义（三态，别混）：
        - 不传：用 contextvars 里的当前空间（网页/API 各自独立）
        - 传 None 或 "all"：不过滤，全库检索
        - 传具体名字：只查那个空间
        """
        coll = self.files if collection == "files" else self.memory

        # 记忆库没有空间概念，过滤条件一律不施加
        where = None
        if collection == "files":
            if space is self._UNSET:
                # 当前空间可能是 "all"（没有界面上下文的入口默认全库），
                # 这时候要真的不过滤，而不是去查一个叫 "all" 的空间
                cur = space_mod.current()
                resolved = space_mod.resolve(cur)
                where = {"space": resolved} if resolved else None
            elif isinstance(space, str):
                resolved = space_mod.resolve(space)
                where = {"space": resolved} if resolved else None
            # space 显式传 None → 不过滤

        try:
            total = coll.count(where=where) if where else coll.count()
        except Exception:
            total = coll.count()
        if total == 0:
            return []

        # 多召回几倍候选，给重排留空间
        n = min(max(top_k * 4, 12), total)
        kwargs = {"query_texts": [query], "n_results": n}
        if where:
            kwargs["where"] = where
        if self.embed_fn:
            kwargs.pop("query_texts")
            kwargs["query_embeddings"] = self.embed_fn([query])

        res = coll.query(**kwargs)

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        q_grams = _query_grams(query)
        out = []
        skipped = 0
        for i, doc in enumerate(docs):
            # 偶尔会读到残缺记录（文本为 None 或空串）。多进程同时打开同一个
            # Chroma 目录时尤其容易碰到。这里直接跳过：一条脏数据不该让整次
            # 检索失败——以前这种情况会抛 AttributeError，被调用方 except 吞掉，
            # 用户看到的就是「明明入库成功，问它却说没有」。
            if not isinstance(doc, str) or not doc.strip():
                skipped += 1
                continue
            vec = 1 - dists[i] if dists and i < len(dists) else 0.0
            cover = _coverage(q_grams, doc)
            meta = metas[i] if metas and i < len(metas) else {}
            out.append(
                {
                    "text": doc,
                    "source": (meta or {}).get("source", "?"),
                    "space": (meta or {}).get("space", space_mod.DEFAULT_SPACE),
                    # 向量占七成、关键词覆盖占三成：语义相近但没提到关键词的片段会掉下去
                    "score": 0.7 * vec + 0.3 * cover,
                    "vector_score": vec,
                    "keyword_hit": cover,
                }
            )

        out.sort(key=lambda d: -d["score"])
        return out[:top_k]

    def stats(self) -> dict:
        spaces = self.spaces()
        return {
            "knowledge_chunks": self.files.count(),
            "memory_chunks": self.memory.count(),
            "spaces": {s["name"]: s["chunks"] for s in spaces},
            "space_count": len(spaces),
            "db_path": str(self.persist_dir),
        }


def _query_grams(text: str) -> set[str]:
    """把问句拆成检索用的词：中文二元字组 + 英文/数字词"""
    s = text.lower()
    grams: set[str] = set()
    for seg in re.sub(r"[^\u4e00-\u9fff]+", " ", s).split():
        if len(seg) == 1:
            grams.add(seg)
        grams.update(seg[i : i + 2] for i in range(len(seg) - 1))
    grams.update(re.findall(r"[a-z0-9][a-z0-9\.\+#_-]{1,}", s))
    return {g for g in grams if g.strip()}


def _coverage(grams: set[str], text: str) -> float:
    """问句里的词有多大比例出现在这段文字里（0~1）"""
    if not grams or not text:
        return 0.0
    low = text.lower()
    hit = sum(1 for g in grams if g in low)
    return hit / len(grams)


def build_embed_fn():
    """
    用 Ollama 的嵌入接口做向量化，避免引入 PyTorch 这套重依赖。
    需要本地有 nomic-embed-text 或 bge-m3 这类嵌入模型。
    """
    import os

    import httpx

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("EMBED_MODEL", "nomic-embed-text")

    def _embed(texts: list[str]) -> list[list[float]]:
        out = []
        with httpx.Client(timeout=60, trust_env=False) as client:
            for t in texts:
                r = client.post(
                    f"{host}/api/embeddings", json={"model": model, "prompt": t}
                )
                r.raise_for_status()
                out.append(r.json()["embedding"])
        return out

    return _embed
