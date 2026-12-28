"""会话持久化：把每轮对话落盘，重启后左侧还能列出历史对话。

设计取舍（三条，都是为了少踩坑）：

1. **一个会话一个 JSON 文件**，不是存成一个大 JSON。
   单个会话损坏不影响其它；删会话就是删一个文件；也不用每次保存都重写全量。
   会话量级在几百个，文件系统扛得住，不需要上 SQLite。

2. **只存 user / assistant 的纯文本，不存 tool 消息**。
   tool 消息必须和同轮的 assistant.tool_calls 严格配对，从磁盘恢复时
   很难保证这个结构完整，少一条 OpenAI 兼容接口就直接 400。
   用户要的是"能看到上次聊了什么"，不是"精确重放工具调用"。

3. **落盘前要剥掉当轮注入的 RAG 上下文**。
   Agent.messages 里的 user content 实际长这样：

       [知识库空间] 本次只检索「开题报告」…
       以下是刚从知识库/记忆里检索到的相关原文…
       来源：xxx.docx
       （大段原文）

       ---

       用户问题：这个项目的经费预算多少

   原样存下来的话，历史里塞满几万字的检索片段：下一轮再召回时会
   和新的片段互相打架，token 也会翻几倍。所以只留 `用户问题：` 之后的部分。
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from .config import config

# 注入块和真实提问之间的分隔线，agent.py 里就是这么拼的：
# 1) RAG/记忆注入：……\n\n---\n\n用户问题：xxx
# 2) 时间类问题：  【权威系统时间】...\n这是本机当前真实时间……\n\n用户问题：xxx
_SPLIT_RE = re.compile(
    r"(?:\n\n---\n\n|【权威系统时间】[^\n]*\n[^\n]*\n\n)用户问题："
)
# 会话保留上限：超过就按最后修改时间删最老的，避免无限增长
MAX_KEEP = 200


def _conversations_dir() -> Path:
    d = config.data_dir / "conversations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def clean_user_text(text: str) -> str:
    """把拼接过的 user 消息还原成用户原话"""
    if not text:
        return ""
    parts = _SPLIT_RE.split(text, maxsplit=1)
    return (parts[-1] if parts else text).strip()


def make_title(text: str, limit: int = 24) -> str:
    """用第一句话当标题：压掉换行、连续空白，超长截断加省略号"""
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if not s:
        return "新对话"
    return s[:limit] + ("…" if len(s) > limit else "")


class ConversationStore:
    """会话的增删改查。全部同步 IO，调用方在 UI 线程里用，单会话几百 KB 级。"""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else _conversations_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ---------- 内部 ----------

    def _path(self, cid: str) -> Path:
        # id 由本模块生成（纯数字字母短横），不直接采信外部传入的路径片段
        safe = re.sub(r"[^a-zA-Z0-9_-]", "", cid or "")
        if not safe:
            raise ValueError("非法的会话 id")
        return self.root / f"{safe}.json"

    def _read(self, cid: str) -> dict | None:
        try:
            p = self._path(cid)
        except ValueError:
            return None
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            # 文件坏了就当没有：让它继续出现在列表里反而点一次崩一次
            return None

    # ---------- 查询 ----------

    def list(self) -> list[dict]:
        """按最近使用倒序列出全部会话"""
        out = []
        for p in self.root.glob("*.json"):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            msgs = data.get("messages") or []
            turns = sum(1 for m in msgs if m.get("role") == "user")
            out.append(
                {
                    "id": data.get("id") or p.stem,
                    "title": data.get("title") or "新对话",
                    "turns": turns,
                    "updated_at": data.get("updated_at") or "",
                    # 排序用文件时间更可靠：JSON 里的时间可能被手工改过
                    "_mtime": p.stat().st_mtime,
                }
            )
        out.sort(key=lambda d: -d["_mtime"])
        for d in out:
            d.pop("_mtime", None)
        return out

    def load(self, cid: str) -> list[dict]:
        """读出可直接喂给 Chatbot / Agent 的消息列表（不含 system）"""
        data = self._read(cid)
        if not data:
            return []
        return [
            {"role": m["role"], "content": m["content"]}
            for m in (data.get("messages") or [])
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

    def title_of(self, cid: str) -> str:
        data = self._read(cid) or {}
        return data.get("title") or "新对话"

    # ---------- 写入 ----------

    def create(self, cid: str | None = None, title: str = "新对话") -> str:
        cid = cid or time.strftime("%Y%m%d-%H%M%S-") + format(
            int(time.time() * 1000) % 0xFFFF, "04x"
        )
        with self._lock:
            p = self._path(cid)
            if not p.exists():
                p.write_text(
                    json.dumps(
                        {
                            "id": cid,
                            "title": title,
                            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "messages": [],
                        },
                        ensure_ascii=False,
                        indent=1,
                    ),
                    encoding="utf-8",
                )
        return cid

    def save(self, cid: str, messages: list[dict], title: str | None = None) -> None:
        """覆盖写入一个会话。

        messages 传 Agent.messages 也行（里面有 system 和 tool），
        这里会自己过滤，调用方不用先清洗。
        """
        clean = []
        for m in messages or []:
            role = m.get("role")
            if role == "user":
                text = clean_user_text(m.get("content") or "")
            elif role == "assistant":
                text = (m.get("content") or "").strip()
            else:
                continue  # system / tool 一律不存
            if text:
                clean.append({"role": role, "content": text})

        old = self._read(cid) or {}
        # 标题一旦定下就不因为后续轮次改写——用户按标题找会话，
        # 标题跟着最后一句话变会让人认不出来
        if title is None:
            title = old.get("title") or "新对话"
            if title == "新对话":
                first_user = next((m["content"] for m in clean if m["role"] == "user"), "")
                title = make_title(first_user)

        payload = {
            "id": cid,
            "title": title,
            "created_at": old.get("created_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "messages": clean,
        }
        with self._lock:
            p = self._path(cid)
            tmp = p.with_suffix(".tmp")
            # 先写临时文件再替换：中途断电最多丢掉这一轮，
            # 不会留下一个半截的 JSON 让整个会话变成"坏文件"
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            tmp.replace(p)
        self.prune()

    def rename(self, cid: str, title: str) -> bool:
        data = self._read(cid)
        if not data:
            return False
        new_title = (title or "").strip()
        if not new_title:
            return False
        data["title"] = new_title[:60]
        data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._path(cid).write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
            )
        return True

    def delete(self, cid: str) -> bool:
        try:
            p = self._path(cid)
        except ValueError:
            return False
        with self._lock:
            if p.exists():
                p.unlink()
                return True
        return False

    def prune(self, keep: int = MAX_KEEP) -> int:
        """只保留最近 keep 个会话，返回删掉的个数"""
        files = sorted(self.root.glob("*.json"), key=lambda p: -p.stat().st_mtime)
        removed = 0
        for p in files[keep:]:
            try:
                p.unlink()
                removed += 1
            except Exception:
                pass
        return removed
