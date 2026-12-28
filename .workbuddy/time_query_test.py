# -*- coding: utf-8 -*-
"""时间类问题回归测试：确定性识别 + 真实时间 + 不被旧记忆污染"""
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, ".")
os.environ["XY_MEMORY_WRITE"] = "0"
os.environ["XY_TRACE"] = "1"

from myagent import bootstrap
from myagent import tracing
from myagent.agent import Agent, _is_time_query
from myagent.config import config
from myagent.llm import build_llm
from myagent.memory import ConversationMemory
from myagent.tools import tool_now

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ✅ {name}")
    else:
        failed += 1
        print(f"  ❌ {name} {detail}")


print("=== 1. 时间类问题识别 ===")
pos = [
    "现在几点？", "今天几号", "当前真实时间是什么", "今天星期几",
    "现在几点了", "告诉我今天的日期", "这会儿几时", "现在是哪一天",
    "北京时间现在几点", "系统当前时间", "what time is it", "what's the date today",
]
neg = [
    "知识库里有多少段内容？", "今天入库了哪些文档",
    "方法论里关于 Temperature 怎么说的", "写一份今天的日报",  # 注意：含"今天"但问的是写文档
    "昨天发生了什么", "现在是几号来着？又问一遍时间",
]
for q in pos:
    check(f"识别为时间类：{q}", _is_time_query(q))
# "写一份今天的日报" 含"今天"但不含时间询问词 → 不应误判
check("不误判：写一份今天的日报", not _is_time_query("写一份今天的日报"))
check("不误判：知识库里有多少段内容？", not _is_time_query("知识库里有多少段内容？"))
check("不误判：方法论里关于 Temperature 怎么说的", not _is_time_query("方法论里关于 Temperature 怎么说的"))

print("\n=== 2. 带真实记忆库的端到端问答 ===")
rag = bootstrap.build_rag()
agent = Agent(build_llm(config), verbose=False, memory=ConversationMemory(rag))
now = tool_now()
now_dt = datetime.strptime(now, "%Y-%m-%d %H:%M:%S %A")
cn_week = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"][now_dt.weekday()]

cases = [
    ("现在几点？", [now_dt.strftime("%H:%M"), now_dt.strftime("%Y-%m-%d")]),
    ("今天几号", [now_dt.strftime("%Y-%m-%d"), f"{now_dt.year}年{now_dt.month}月{now_dt.day}日", f"{now_dt.day}号", f"{now_dt.day} 号"]),
    ("当前真实时间是什么", [now_dt.strftime("%Y-%m-%d"), now_dt.strftime("%H:%M"), f"{now_dt.month}月{now_dt.day}日"]),
    ("今天星期几", [cn_week]),
    ("现在几点了？", [now_dt.strftime("%H:%M")]),
]
for q, expects in cases:
    before = len(tracing.recent(200))
    answer = agent.run(q)
    after = tracing.recent(200)[before:]
    has_now = any(r["tool"] == "now" for r in after)
    # 5 道题连跑可能跨分钟，按回答时刻重新算 HH:MM，允许前后一分钟
    cur_dt = datetime.strptime(tool_now(), "%Y-%m-%d %H:%M:%S %A")
    minutes = {(cur_dt - timedelta(minutes=d)).strftime("%H:%M") for d in (0, 1, 2)}
    hit = any(e in answer for e in expects) or any(m in answer for m in minutes)
    no_stale = "2026-11-01" not in answer and "13点38分" not in answer
    check(f"{q} → 命中当前时间", hit, f"| 答：{answer[:90]}")
    check(f"{q} → 记录 now 调用", has_now)
    check(f"{q} → 无旧日期污染", no_stale)

print("\n=== 3. 上下文注入隔离 ===")
check("时间类问题不注入 RAG/记忆上下文", agent._retrieve_context("现在几点？") == "")
check("非时间类问题仍正常注入", bool(agent._retrieve_context("知识库里有多少段内容？")))

print(f"\n结果：{passed} 通过，{failed} 失败")
sys.exit(0 if failed == 0 else 1)
