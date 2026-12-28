# -*- coding: utf-8 -*-
"""桌面操作能力回归：不让时效追问连坐，不让 7B 否认本机能力。

跑法：.venv/Scripts/python.exe .workbuddy/desktop_action_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myagent import bootstrap, tracing  # noqa: E402
from myagent.agent import (  # noqa: E402
    Agent,
    _is_capability_query,
    _is_entity_followup,
    _is_freshness_query,
    _is_gui_control_request,
    _is_local_action,
)
from myagent.config import config  # noqa: E402
from myagent.llm import UnavailableLLM, build_llm  # noqa: E402
from myagent.memory import ConversationMemory  # noqa: E402

ok = 0
fail = 0


def check(name: str, cond: bool, extra: str = ""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  [PASS] {name}")
    else:
        fail += 1
        print(f"  [FAIL] {name}  {extra}")


print("=" * 60)
print("1. 意图分类")
local_pos = ["在桌面新建一个word文档", "把报告存到我的文档里", "帮我在桌面建个文件", "在下载目录保存一份表格"]
local_neg = ["告诉我当前较为流行的几个AI工具", "现在几点", "帮我写一个总结", "知识库里有多少段内容"]
for q in local_pos:
    check(f"本地动作命中: {q}", _is_local_action(q))
for q in local_neg:
    check(f"本地动作不误判: {q}", not _is_local_action(q))

cap_pos = ["你不能操作吗", "你能直接在我电脑上写文件吗", "你可不可以操作我的电脑"]
cap_neg = ["在桌面新建一个word文档", "workbudy呢", "今天几号"]
for q in cap_pos:
    check(f"能力问句命中: {q}", _is_capability_query(q))
for q in cap_neg:
    check(f"能力问句不误判: {q}", not _is_capability_query(q))

check("实体追问: workbudy呢", _is_entity_followup("workbudy呢"))
check("实体追问: Claude 呢", _is_entity_followup("Claude 呢"))
check("不连坐: 在桌面新建一个word文档", not _is_entity_followup("在桌面新建一个word文档"))
check("不连坐: 你不能操作吗", not _is_entity_followup("你不能操作吗"))
check("不连坐: 帮我写一个总结", not _is_entity_followup("帮我写一个总结"))
check("时效问句不误伤", _is_freshness_query("告诉我当前较为流行的几个AI工具"))

print("=" * 60)
print("2. 能力声明与打回检测")
sysmsg = Agent(UnavailableLLM(), verbose=False).messages[0]["content"]
check("提示词明确禁止否认操作能力", "我不能直接在您的电脑上进行操作" in sysmsg)
check("提示词禁止只给右键教程", "右键桌面" in sysmsg)
check("提示词包含桌面可写路径", any(str(d) in sysmsg for d in config.write_dirs))
check(
    "检测否认说法",
    Agent._claims_cannot_act("我不能直接在您的电脑上进行操作，但我可以指导您如何新建 Word 文档"),
)
check("检测只给步骤", Agent._claims_cannot_act("您可以按照以下步骤操作：1. 打开 Word"))
check("不误伤正面回答", not Agent._claims_cannot_act("能，我可以直接帮你在桌面创建文档"))

print("=" * 60)
print("3. 端到端：时效 → 桌面新建 → 能力追问")
llm = build_llm(config)
rag = bootstrap.build_rag()
agent = Agent(llm, verbose=False, memory=ConversationMemory(rag))

desk = next((d for d in config.write_dirs if d.name.lower() == "desktop"), None)
if desk is None:
    check("找到桌面目录", False, str(config.write_dirs))
else:
    # 按桌面文件集合的增量判定，模型自己起什么文件名都算
    before = set(desk.glob("*.docx")) | set(desk.glob("*.md")) | set(desk.glob("*.txt"))

    def tools_since(n):
        return [x["tool"] for x in tracing.recent(200)[n:]]

    b1 = len(tracing.recent(200))
    a1 = agent.run("告诉我当前较为流行的几个AI工具")
    c1 = tools_since(b1)
    check("第 1 轮联网", "search_web" in c1, str(c1))

    b2 = len(tracing.recent(200))
    a2 = agent.run("workbudy呢")
    c2 = tools_since(b2)
    check("第 2 轮追问联网", "search_web" in c2, str(c2))

    b3 = len(tracing.recent(200))
    a3 = agent.run("在桌面新建一个word文档")
    c3 = tools_since(b3)
    check("第 3 轮不被时效连坐（不联网）", "search_web" not in c3, str(c3))
    check("第 3 轮真实调用 write_file", "write_file" in c3, str(c3))
    created = (set(desk.glob("*.docx")) | set(desk.glob("*.md")) | set(desk.glob("*.txt"))) - before
    check("桌面真的生成了文档", bool(created), str(created))
    check("回答不再否认操作能力", "我不能直接在" not in a3, a3[:200])

    b4 = len(tracing.recent(200))
    a4 = agent.run("你不能操作吗")
    c4 = tools_since(b4)
    check("第 4 轮不被时效连坐（不联网）", "search_web" not in c4, str(c4))
    check("第 4 轮承认能操作", "能" in a4 and "不能直接在" not in a4, a4[:200])

    for p in created:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass
    check("测试文件已清理", not any(p.exists() for p in created))

print("=" * 60)
print("4. GUI 鼠标诉求与「谎报写入」误报")
gui_q = "我想让你拥有能够模拟鼠标移动，通过移动鼠标操作电脑，而不是内部访问才能操作电脑"
check("识别 GUI 鼠标诉求", _is_gui_control_request(gui_q))
check("GUI 诉求不误判为本机写请求", not _is_local_action(gui_q))
check("GUI 诉求不算写文件请求", not Agent._goal_wants_write(gui_q))
check("普通能力问句不算 GUI 诉求", not _is_gui_control_request("你不能操作吗"))
check("桌面写文档不算 GUI 诉求", not _is_gui_control_request("在我桌面上创建一个word文档"))

if desk is not None:
    agent2 = Agent(llm, verbose=False, memory=ConversationMemory(rag))
    before2 = set(desk.glob("*.docx")) | set(desk.glob("*.md")) | set(desk.glob("*.txt"))

    b5 = len(tracing.recent(200))
    q5 = "在我桌面上创建一个word文档里面写XY超神测试"
    a5 = agent2.run(q5)
    c5 = tools_since(b5)
    made = (set(desk.glob("*.docx")) | set(desk.glob("*.md")) | set(desk.glob("*.txt"))) - before2
    check("写文档真的调用了 write_file", "write_file" in c5, str(c5))
    check("桌面真的生成了文档", bool(made), str(made))
    check("回答不带谎报警告", "你的文件还没有生成" not in a5, a5[:200])

    b6 = len(tracing.recent(200))
    a6 = agent2.run(gui_q)
    c6 = tools_since(b6)
    check("GUI 诉求不联网", "search_web" not in c6, str(c6))
    check("GUI 诉求不写文件", "write_file" not in c6, str(c6))
    check("如实承认不能模拟鼠标", ("不能" in a6 or "无法" in a6) and "鼠标" in a6, a6[:200])
    check("不把建文件说成能操作界面", "能。我可以直接在您的桌面" not in a6, a6[:200])
    check("不误报「文件还没有生成」", "你的文件还没有生成" not in a6, a6[:200])

    for p in made:
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass
    check("第 4 部分测试文件已清理", not any(p.exists() for p in made))

print("=" * 60)
print(f"通过 {ok} 项，失败 {fail} 项")
sys.exit(0 if fail == 0 else 1)
