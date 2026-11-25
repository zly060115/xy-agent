"""长期对话记忆

两个职责：
1. **存**：每轮对话（用户目标 + 最终回复）写入 ChromaDB 的 chat_memory
   向量库，重启服务也不丢。
2. **取**：回答新问题前，按语义检索相关的历史片段注入上下文，
   让 Agent 能"想起"以前聊过的东西——这就是长期记忆的工作方式。

与知识库（knowledge_files）的区别：那里存的是文档资料，这里存的是
Agent 和用户实际聊过的内容。分开存放，检索互不污染。

写入做了两道卫生控制：
- 太短的闲聊（"你好""谢谢"）不入库，纯噪声
- 用内容哈希做主键 upsert，同一句话反复说不会堆出重复条目
"""

import hashlib
import os
import re
from datetime import datetime

# 低于这个字数的对话不值得记忆
MIN_CHARS = 30
# 单条记忆的长度上限（超长回复截断存摘要头）
MAX_CHARS = 2000
# 每次回忆最多注入几条
MAX_RECALL = 3
# 相关度低于这个值的记忆不注入（避免硬塞无关内容）
MIN_SCORE = 0.5

# 这些特征说明 Agent 当时没答上来。这种对话绝不能存：
# "找不到相关信息"和未来的提问字面最像，存了会霸占检索结果，
# 让 Agent 反复"想起"自己失败的经历
FAILURE_MARKS = (
    "没有找到相关", "找不到相关", "没有相关信息", "无法回答",
    "我不确定", "我不清楚", "需要您提供", "请提供更多",
    "超出我的", "没有这个信息",
    # 下面这些是"我做不到"的说法，同样不能当成经验留下来。
    # 以前漏了它们，结果「请提供文档的路径」「无法直接在桌面创建」
    # 这类回答被反复召回，7B 照着复述，用户看到的就是"它永远做不到"。
    "请提供文档", "请提供该文档", "请提供路径", "请提供文件",
    "无法直接", "权限限制", "我无法访问", "无法访问该文档", "做不到",
)

# 模型偶尔不真的调工具，而是把"工具名 + 参数"当正文吐出来（实测出现过
# "knowledge_stats {}" 这种）。它既不是答案也不算失败，但字面和后续提问
# 高度相似：一旦进记忆就会被反复召回，模型看到历史里这样答过就照着抄。
# 于是错误自我固化——同一句话连问三次，三次都输出 tool 名。
# 这类回复一律不记忆。
_BARE_CALL_RE = re.compile(r"^\s*[a-zA-Z_][a-zA-Z0-9_]*\s*(\{.*\}|\(\s*\))\s*$", re.S)


def _is_bare_call(reply: str) -> bool:
    """这条回复是不是"把工具调用当正文吐出来"的半成品。

    两种形态都见过：`knowledge_stats {}`（带空参数）和光秃秃一个
    `knowledge_stats`。后者更隐蔽——看起来像个正常短回答，
    但它是模型忘了"要真的调用"、只念了工具名。
    只对"整句就是一个工具名"的情况判定，正常回答不会误伤。
    """
    if _BARE_CALL_RE.match(reply):
        return True
    name = reply.strip()
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
        return False
    try:
        from .tools import TOOLS

        return name in TOOLS
    except Exception:
        # 工具表导入失败不该影响记忆功能本身，按"不是"处理
        return False


class ConversationMemory:
    def __init__(self, rag, enabled: bool = True):
        self.rag = rag  # 复用 RAGStore 里的 chat_memory collection 和嵌入函数
        self.enabled = enabled

    # ---------- 存 ----------

    def remember(self, user_text: str, reply: str) -> bool:
        """把一轮对话存入长期记忆。返回是否写入"""
        if not (self.enabled and self.rag):
            return False
        # 评测/批处理场景要关掉写入：跑 20 道题就往真实记忆里塞 20 条，
        # 下次真用户提问时召回的全是评测题，等于污染了产品数据。
        # 设置 XY_MEMORY_WRITE=0 即可只读不写。
        if os.getenv("XY_MEMORY_WRITE", "1").strip().lower() in ("0", "false", "off", "no"):
            return False

        user_text = (user_text or "").strip()
        reply = (reply or "").strip()
        if not user_text or not reply:
            return False
        if any(m in reply for m in FAILURE_MARKS):
            return False  # 没答上来的对话不入库
        if _is_bare_call(reply):
            return False  # 把工具调用当正文吐出来的半成品，不入库

        text = f"用户：{user_text}\n\nXY：{reply[:MAX_CHARS]}"
        if len(text) < MIN_CHARS:
            return False  # "你好/谢谢"这类短交互没有记忆价值

        # 内容哈希做主键：同一段对话重复发生时覆盖旧条目，不堆积
        cid = "chat::" + hashlib.md5(text.encode("utf-8")).hexdigest()[:16]

        meta = {
            "source": "对话记忆",
            "kind": "chat",
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        kwargs = {"ids": [cid], "documents": [text], "metadatas": [meta]}
        if self.rag.embed_fn:
            kwargs["embeddings"] = self.rag.embed_fn([text])

        try:
            self.rag.memory.upsert(**kwargs)
            return True
        except Exception:
            return False

    # ---------- 取 ----------

    def recall(self, query: str, top_k: int = MAX_RECALL) -> list[dict]:
        """按语义检索相关的历史对话，返回 [{text, ts, score}]"""
        if not (self.enabled and self.rag):
            return []

        coll = self.rag.memory
        total = coll.count()
        if total == 0:
            return []

        n = min(max(top_k * 4, 8), total)
        kwargs = {"n_results": n}
        if self.rag.embed_fn:
            kwargs["query_embeddings"] = self.rag.embed_fn([query])
        else:
            kwargs["query_texts"] = [query]

        try:
            res = coll.query(**kwargs)
        except Exception:
            return []

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        from .rag import _query_grams, _coverage

        q_grams = _query_grams(query)
        out = []
        for i, doc in enumerate(docs):
            vec = 1 - dists[i] if dists else 0.0
            cover = _coverage(q_grams, doc)
            score = 0.7 * vec + 0.3 * cover
            if score < MIN_SCORE:
                continue
            out.append(
                {
                    "text": doc,
                    "ts": (metas[i] or {}).get("ts", ""),
                    "score": round(score, 3),
                }
            )
        out.sort(key=lambda d: -d["score"])
        return out[:top_k]

    def stats(self) -> dict:
        return {"memory_chunks": self.rag.memory.count() if self.rag else 0}

    @staticmethod
    def format_block(hits: list[dict]) -> str:
        """把检索到的记忆拼成上下文块

        两个刻意的约束：

        1. **答案截断到 120 字**。记忆里的完整答案会被 7B 直接抄——实测
           问「知识库里有多少段」，召回一条「知识库里有 31 段内容」之后，
           它就不再调 knowledge_stats，而是把工具名当正文吐出来
           （`knowledge_stats`／`knowledge_stats {}`），同一句话连问三次
           三次如此。截短之后抄不到完整答案，只能去查。

        2. **块头写死"必须重新核实"**。光截断不够，模型仍会以为"这题答过"。
           数字类答案本来就会变（31 段在入库前是 4 段），把过时结论当事实，
           比不回答更糟。
        """
        if not hits:
            return ""
        lines = []
        for h in hits:
            ts = f"（{h['ts']}）" if h.get("ts") else ""
            text = h["text"]
            # 只截 XY 的回答，用户问的那句保留——它才是判断
            # "这条旧话题值不值得参考"的依据
            if "XY：" in text:
                ask, ans = text.split("XY：", 1)
                ans = ans.strip()
                if len(ans) > 120:
                    ans = ans[:120] + "…"
                text = f"{ask}XY：{ans}"
            lines.append(f"- {text}{ts}")
        return (
            "以下是你们之前聊过的同类话题，只能用来确认背景和你的措辞习惯。"
            "其中的数字、结论、文件内容都可能已经过时，不能直接当答案复述；"
            "要回答当前问题，仍必须先调用工具（knowledge_stats / search_knowledge 等）"
            "重新核实：\n" + "\n".join(lines)
        )
