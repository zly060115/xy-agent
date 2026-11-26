# 工具调用追踪（trace）
#
# 每次 execute_tool 落一条记录：调了什么、传了什么、跑了多久、结果如何。
# 双份存储：
# - 内存保留最近 N 条 → 界面 / API 直接取（"本次回答调了哪些工具"）
# - 磁盘按天落 jsonl → 历史回查、统计每个工具的 p95 耗时（超时参数的依据）
#
# 开关：XY_TRACE=0 只关磁盘落盘，内存照记（开销极小）。
# run 概念预留：agent.run() 以后调 start_run()/end_run() 可把一次回答的
# 全部调用串成一组；现在先按时间顺序记，不影响使用。
#
# 原则：trace 是旁路。记不上就记不上，绝不让主流程因为它出错。

import json
import os
import threading
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

from .config import config

PREVIEW_CHARS = 300   # 单条记录里 args/reason/输出的截断长度
RECENT_MAX = 200      # 内存里最多留多少条

_lock = threading.Lock()
_recent: list[dict] = []
_run_id: ContextVar = ContextVar("xy_run_id", default="")


def traces_dir() -> Path:
    d = config.data_dir / "traces"
    d.mkdir(parents=True, exist_ok=True)
    return d


def current_run_id() -> str:
    return str(_run_id.get())


def set_run(run_id: str):
    """标记"从现在起的工具调用属于这次运行"，返回还原用的 token。"""
    return _run_id.set(str(run_id or ""))


def reset_run(token) -> None:
    _run_id.reset(token)


def _short(x) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    s = (s or "").strip().replace("\n", " ")
    return s[:PREVIEW_CHARS]


def record(
    name: str,
    args: dict,
    reason: str,
    duration_ms: float,
    ok: bool,
    error: str = "",
    output: str = "",
) -> dict:
    """记一条工具调用。由 tools.execute_tool 调用，其他地方不要直接调。"""
    rec = {
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "run_id": current_run_id(),
        "tool": name,
        "args": _short(args),
        "reason": _short(reason),
        "ok": bool(ok),
        "error": error,
        "ms": round(duration_ms, 1),
        "output_preview": _short(output),
        "output_chars": len(output or ""),
    }
    with _lock:
        _recent.append(rec)
        if len(_recent) > RECENT_MAX:
            del _recent[: len(_recent) - RECENT_MAX]
    if os.getenv("XY_TRACE", "").strip() != "0":
        _append_jsonl(rec)
    return rec


def _append_jsonl(rec: dict) -> None:
    try:
        path = traces_dir() / f"{datetime.now():%Y-%m-%d}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass  # 旁路失败不影响主流程


def recent(n: int = 20) -> list[dict]:
    """最近 n 条（新的在后）。"""
    with _lock:
        return [dict(r) for r in _recent[-n:]]


def stats() -> dict:
    """按工具聚合最近记录：次数、成功率、平均/p95/最慢耗时（毫秒）。"""
    with _lock:
        rows = list(_recent)
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["tool"], []).append(r)
    out = {}
    for name, rs in sorted(by.items()):
        ms = sorted(r["ms"] for r in rs)
        ok = sum(1 for r in rs if r["ok"])
        p95 = ms[max(0, int(len(ms) * 0.95) - 1)] if ms else 0.0
        out[name] = {
            "calls": len(rs),
            "ok": ok,
            "fail": len(rs) - ok,
            "avg_ms": round(sum(ms) / len(ms), 1),
            "p95_ms": p95,
            "max_ms": ms[-1],
        }
    return out


def clear_memory() -> int:
    """只清内存缓冲，不动磁盘文件。"""
    with _lock:
        n = len(_recent)
        _recent.clear()
    return n
