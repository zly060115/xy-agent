# -*- coding: utf-8 -*-
"""时效类问题 + search_web 回归测试"""
import sys
import types
from unittest.mock import patch

sys.path.insert(0, ".")

from myagent import tracing
from myagent.agent import Agent, _is_freshness_query, _is_time_query
from myagent import bootstrap
from myagent.config import config
from myagent.llm import build_llm
from myagent.memory import ConversationMemory
from myagent.tools import _bing_search, _web_clean, execute_tool

passed = 0
failed = 0


def check(label, cond, info=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ✅ {label}")
    else:
        failed += 1
        print(f"  ❌ {label} {info}")


print("=== 1. 时效问句识别 ===")
pos = [
    "告诉我当前较为流行的几个AI工具",
    "目前最热门的大模型有哪些",
    "2026年最新发布的AI产品",
    "现在主流的Agent框架",
    "今年流行的AI助手排行",
    "latest AI tools",
]
neg = [
    "现在几点",
    "今天几号",
    "知识库里有多少段内容",
    "开题报告里经费预算多少",
    "方法论里怎么讲 Harness",
    "帮我写一个总结",
]
for q in pos:
    check(f"命中: {q}", _is_freshness_query(q))
for q in neg:
    check(f"不误判: {q}", not _is_freshness_query(q))

print("=== 2. Bing HTML 解析（离线） ===")
sample = (
    '<li class="b_algo"><h2><a href="https://www.workbuddy.cn/">'
    "<strong>WorkBuddy</strong> - AI Agent</a></h2>"
    "<div class=\"b_caption\"><p>腾讯出品的 AI 办公工作台…阅读更多</p></div></li>"
    '<li class="b_algo"><h2><a href="https://example.com">Other</a></h2></li>'
)
fake_resp = types.SimpleNamespace(text=sample, raise_for_status=lambda: None)
with patch("requests.get", return_value=fake_resp):
    rows = _bing_search("test")
check("解析出 2 条", len(rows) == 2, rows)
check("标题去标签", rows and rows[0]["title"] == "WorkBuddy - AI Agent", rows)
check("摘要去阅读更多", rows and rows[0]["body"] == "腾讯出品的 AI 办公工作台", rows)
check("HTML 反转义", _web_clean("A &amp; B") == "A & B")

print("=== 3. search_web 真实联网 ===")
r = execute_tool("search_web", {"query": "WorkBuddy 腾讯 AI 办公助手"})
check("返回网页搜索结果", "网页搜索结果" in r, r[:120])
check("含 WorkBuddy 实时信息", "WorkBuddy" in r and "腾讯" in r, r[:200])
check("无 DDGS 后端报错", "return None" not in r and "搜索失败" not in r, r[:200])

print("=== 4. 端到端两轮时效问答 ===")
llm = build_llm(config)
rag = bootstrap.build_rag()
agent = Agent(llm, verbose=False, memory=ConversationMemory(rag))
q1 = "告诉我当前较为流行的几个AI工具"
q2 = "workbudy呢"
b1 = len(tracing.recent(200))
a1 = agent.run(q1)
c1 = [x["tool"] for x in tracing.recent(200)[b1:]]
b2 = len(tracing.recent(200))
a2 = agent.run(q2)
c2 = [x["tool"] for x in tracing.recent(200)[b2:]]
check("第 1 轮调用了 search_web", "search_web" in c1, c1)
check("第 2 轮追问也调用了 search_web", "search_web" in c2, c2)
check("第 2 轮答出腾讯 WorkBuddy", "WorkBuddy" in a2 and "腾讯" in a2, a2[:200])
check("不再说「根据我之前检索到的信息」", "根据我之前检索到的信息" not in a1 + a2)
check("不再胡猜成 Harness 调度层", "Harness" not in a1 + a2)

print(f"\n结果: {passed}/{passed + failed} 通过")
sys.exit(0 if failed == 0 else 1)
