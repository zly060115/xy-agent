"""
Gradio 网页端

功能：
- 对话式交互
- 文件上传入库（走同一套安全校验 + 人工确认）
- 知识库状态展示
- 风格的切换与保存

安全说明：
网页端的文件读取统一走 SafeFileReader，上传的文件会先落到临时目录，
再经白名单校验后才解析，避免绕过策略。
"""

import json
import os
import queue
import shutil
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from myagent.agent import Agent
from myagent.confirm import ConfirmGateway
from myagent.config import config
from myagent.conversations import ConversationStore
from myagent.memory import ConversationMemory
from myagent.sessions import AgentPool
from myagent import bootstrap, providers, settings
from myagent import space as space_mod
from myagent.llm import UnavailableLLM, build_llm, ping
from myagent.rag import RAGStore, build_embed_fn
from myagent.runtime import set_runtime
from myagent.safe_reader import SafeFileReader

# 对外 HTTP 接口（/api/v1），路由在 launch 时挂到 Gradio 自带的 FastAPI 上
import api as api_module

# ---------- 初始化运行时 ----------
# 装配细节在 myagent/bootstrap.py —— MCP 服务进程共用同一份，
# 避免"网页能用的模型，MCP 里报错"这类两处漂移的问题
ENV_BASELINE = bootstrap.load_env_config()
bootstrap.apply_saved_or_env(ENV_BASELINE)
LLM, STARTUP_ERR = bootstrap.build_llm_or_unavailable()
RAG = bootstrap.build_rag()
READER = bootstrap.build_reader(LLM)

# --- 上传目录：加进白名单，这样上传的文件也能通过安全校验 ---
UPLOAD_DIR = config.uploads_dir
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
for _d in (UPLOAD_DIR, config.workspace_dir, config.data_dir):
    _d.mkdir(parents=True, exist_ok=True)
    if _d.resolve() not in READER.allowed_dirs:
        READER.allowed_dirs.append(_d.resolve())

# 网页模式下确认由前端弹窗处理；这里用 callback 模式
GATEWAY = ConfirmGateway(mode="callback", timeout=120)
set_runtime(llm=LLM, rag=RAG, reader=READER, gateway=GATEWAY)

def _make_agent() -> Agent:
    """
    造一个会话专属的 Agent。

    LLM 和 RAG 是共享的（换模型、加知识库对所有会话立即生效），
    只有 messages 跟着会话走 —— 这就是 AgentPool 存在的理由。
    style_prompt 由 Agent.__init__ 自己从环境变量读，新会话自动继承。
    """
    return Agent(
        LLM,
        max_steps=config.max_steps,
        verbose=False,
        memory=ConversationMemory(RAG),
    )


# 会话池：网页按「会话 id」分配实例，外部接口用调用方给的 session_id。
# 以前这里是 AGENT 模块级单例，两个调用方会共用同一份对话历史。
POOL = AgentPool(
    _make_agent,
    max_sessions=int(os.getenv("MAX_SESSIONS", "16")),
    ttl=float(os.getenv("SESSION_TTL", "1800")),
)

# 会话落盘：内存里的 POOL 只管"正在用"的几个，磁盘负责"聊过的全部"。
# 两者 id 是同一套——切换会话时按 id 从磁盘把消息装回 Agent。
STORE = ConversationStore()

# 会话池与检索器交给 API 层，必须在 launch 之前
api_module.bind(POOL, RAG)


# ---------- 回调 ----------

# 检索范围下拉的第一项：不套任何空间过滤，就是正常对话
ALL_CHOICE = "全部空间（不过滤）"
ALL_SPACE = "all"


def space_choices() -> list[str]:
    """真实空间列表（改名/删除下拉用，不能含「全部空间」）"""
    return [f"{s['label']} · {s['chunks']}段" for s in RAG.spaces()]


def space_filter_choices() -> list[str]:
    """检索范围下拉：首位是「不过滤」，其余是真实空间"""
    return [ALL_CHOICE] + space_choices()


def _space_from_choice(choice: str) -> str:
    """把「开题报告 · 12段」还原成「开题报告」；「全部空间」还原成 all"""
    s = (choice or "").strip()
    if s == ALL_CHOICE or s.startswith("全部空间"):
        return ALL_SPACE
    if " · " in s:
        s = s.rsplit(" · ", 1)[0].strip()
    return space_mod.normalize(s)


def default_space() -> str:
    """默认检索范围：全部空间（不过滤）。

    普通对话不该被某个项目的知识库绑住——问时间、聊文件、跨资料提问
    都应该正常进行。只有用户在左栏主动选中某个空间时，检索才按它过滤，
    且这个选择只作用于当前对话，新建对话会回到「全部空间」。
    """
    return ALL_SPACE


def ingest_space(choice: str) -> str:
    """把检索范围下拉值换成入库目标空间。

    选「全部空间（不过滤）」时落到「通用」空间——不能把 "all" 当成
    真实空间名写进 Chroma，否则数据进了名为 all 的空间，正常对话反而搜不到。
    """
    raw = _space_from_choice(choice) if choice else ALL_SPACE
    return space_mod.DEFAULT_SPACE if space_mod.is_all(raw) else raw


def space_brief(cur: str | None = None) -> str:
    """顶部一行：当前空间 + 其它空间概览"""
    spaces = RAG.spaces()
    if not spaces:
        return (
            "知识库还没有内容。先去「文档入库」上传文件，"
            "填一个空间名（比如项目名），资料就会按空间分开。"
        )
    cur = cur or space_mod.current()
    if space_mod.is_all(cur):
        names = "、".join(f"{s['label']}（{s['chunks']}段）" for s in spaces)
        return f"当前检索范围：**全部空间**（不过滤，正常对话）。已有空间：{names}。"
    others = [f"{s['label']}（{s['chunks']}段）" for s in spaces if s["name"] != cur]
    txt = f"当前检索范围：**{space_mod.label(cur)}**。"
    if others:
        txt += "　其他空间：" + "、".join(others)
    return txt


# ---------- 会话（左栏列表） ----------

def conv_choices() -> list[tuple[str, str]]:
    """左栏列表的选项：(显示标题, 会话 id)

    标题后面带轮次：一堆同名「新对话」光看标题分不出哪个是刚聊的。
    """
    out = []
    for d in STORE.list():
        label = d["title"]
        if d["turns"]:
            label = f"{label}  ·{d['turns']}"
        out.append((label, d["id"]))
    return out


def hydrate(cid: str) -> None:
    """把磁盘上的历史装回内存里的 Agent。

    只在内存为空时装：同一会话连着聊，第二轮不该把刚存下去的
    再叠加一遍（否则每问一句历史就翻一倍）。
    """
    if not cid:
        return
    try:
        slot = POOL.get(cid)
    except Exception:
        return
    if len(slot.agent.messages) > 1:
        return
    msgs = STORE.load(cid)
    if msgs:
        slot.agent.messages.extend(msgs)


def chat_fn(message: str, history: list, space_choice: str = "", conv_id: str = ""):
    if not message.strip():
        return "", history, gr.update(), conv_id

    cid = (conv_id or "").strip() or STORE.create()
    hydrate(cid)
    sp = _space_from_choice(space_choice) or default_space()
    try:
        reply = POOL.run(cid, message, space=sp)
    except Exception as e:
        reply = f"出错了：{type(e).__name__}: {e}"
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply},
    ]
    # 直接存 Agent.messages：里面混着 system / tool 消息，
    # ConversationStore 会自己过滤，这里不用先清洗
    try:
        STORE.save(cid, POOL.get(cid).agent.messages)
    except Exception as e:
        print(f"[warn] 会话保存失败 {cid}: {type(e).__name__}: {e}")
    return "", history, gr.update(choices=conv_choices(), value=cid), cid


def switch_conv(cid: str):
    """点左栏里的历史对话：把消息读出来铺到聊天区

    输出只绑了 [chatbot, conv_title_tb] 两个组件，返回值必须严格是两个；
    多返回一个会让 Gradio 把 chatbot 整个标成「错误」。
    """
    if not cid:
        return [], ""
    hydrate(cid)
    return STORE.load(cid), STORE.title_of(cid)


def new_conv():
    """新建对话：范围一并回到「全部空间」，不继承上一个对话的过滤"""
    cid = STORE.create()
    return (
        [],
        "新对话",
        gr.update(choices=conv_choices(), value=cid),
        cid,
        gr.update(value=ALL_CHOICE),
        space_brief(ALL_SPACE),
    )


def rename_conv(cid: str, title: str):
    if not cid:
        return "先选一个对话", gr.update()
    if not STORE.rename(cid, title):
        return "标题不能为空", gr.update()
    return (
        f"已改名为「{(title or '').strip()[:20]}」",
        gr.update(choices=conv_choices(), value=cid),
    )


def delete_conv(cid: str, confirm: bool):
    """输出绑定 6 个：[mgmt_out, conv_list, conv_state, conv_del_ck, chatbot, conv_title_tb]"""
    if not cid:
        return "先选一个对话", gr.update(), cid, gr.update(), [], ""
    if not confirm:
        return "请先勾选「确认删除」", gr.update(), cid, gr.update(), gr.update(), gr.update()
    STORE.delete(cid)
    POOL.drop(cid)  # 内存里的也扔掉，否则删掉了还能接着聊
    opts = conv_choices()
    nxt = opts[0][1] if opts else ""
    return (
        "已删除",
        gr.update(choices=opts, value=nxt or None),
        nxt,
        gr.update(value=False),
        STORE.load(nxt) if nxt else [],
        STORE.title_of(nxt) if nxt else "新对话",
    )


def reset_chat(cid: str = ""):
    """清空某个对话的上下文，但保留这个会话本身（标题也保留）。"""
    if not cid:
        return [], "没有选中的对话", cid
    POOL.drop(cid)
    STORE.save(cid, [])
    return [], "已清空这个对话的上下文", cid


def ingest_fn(file_obj, space_choice: str = ""):
    """网页上传 → 解析入库

    space_choice 可以是已有空间（下拉里选的），也可以是用户直接敲的新名字。

    返回 5 个值：结果文本、顶部空间下拉、空间表格、改名下垃、删除下拉。
    入库可能新建一个空间，这几处不同步的话，用户在「知识库」页看不到刚建的空间，
    或者下拉里选不到它（Gradio 客户端会直接报 "not in the list of choices"）。
    """
    def _upd(msg: str):
        return msg, gr.update(), gr.update(), gr.update(), gr.update()

    if not file_obj:
        return _upd("请先选择一个文件")

    sp = ingest_space(space_choice)

    src = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    if not src.exists():
        return _upd(f"文件不存在: {src}")

    # 拷到 uploads 目录，确保在白名单内
    dest = UPLOAD_DIR / src.name
    try:
        shutil.copy2(src, dest)
    except Exception as e:
        return _upd(f"复制失败: {e}")

    from myagent.tools import execute_tool

    # 网页模式下跳过二次确认（用户主动上传本身就是授权行为），
    # 但仍走完整的白名单 + 只读 + 格式校验
    old_mode = GATEWAY.mode
    GATEWAY.mode = "auto_approve"
    token = space_mod.set_current(sp)
    try:
        result = execute_tool("ingest_local_file", {"path": str(dest)})
    finally:
        space_mod.reset_current(token)
        GATEWAY.mode = old_mode

    filter_opts = space_filter_choices()
    manage_opts = space_choices()
    new_val = next((o for o in filter_opts if _space_from_choice(o) == sp), None)
    # 入库后把左栏范围切到刚存入的空间，方便接着追问；这只影响当前对话
    manage_upd = gr.update(choices=manage_opts, value=None)
    top_upd = (
        gr.update(choices=filter_opts, value=new_val)
        if new_val
        else gr.update(choices=filter_opts, value=ALL_CHOICE)
    )
    return result, top_upd, spaces_table(sp), manage_upd, manage_upd


def _copy_to_uploads(src: Path) -> Path:
    """把上传文件复制到 uploads/。

    同名文件可能被 WPS 或杀毒扫描短暂占用，覆盖会抛 WinError 32，
    这时自动换一个带时间戳的名字重试，不让整个分析流程失败。
    """
    dest = UPLOAD_DIR / src.name
    try:
        shutil.copy2(src, dest)
        return dest
    except (PermissionError, OSError) as first_err:
        stamp = time.strftime("%H%M%S")
        alt = UPLOAD_DIR / f"{src.stem}_{stamp}{src.suffix}"
        try:
            shutil.copy2(src, alt)
            return alt
        except Exception:
            raise first_err


def analyze_fn(file_obj, also_ingest: bool, space_choice: str = ""):
    """上传文档 → 分析重点（默认不入库），可选同时入库。

    用生成器分步推送进度：长文档要跑一两个分钟，
    期间必须让用户看到"在动"，否则会以为卡死。
    """
    if not file_obj:
        yield "请先选择一个文件"
        return

    src = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    if not src.exists():
        yield f"文件不存在: {src}"
        return

    src = src.resolve()
    try:
        dest = _copy_to_uploads(src)
    except Exception as e:
        yield f"复制失败: {e}"
        return

    from myagent.analyst import DocumentAnalyst

    size_kb = max(1, src.stat().st_size // 1024)

    # 单张图片：直接给识别结果，套文档报告模板反而看不懂
    if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff"}:
        from myagent.image_reader import organize_ocr, read_image

        yield f"正在识别图片 `{src.name}`（{size_kb} KB）…"
        try:
            res = read_image(dest.read_bytes(), LLM)
        except Exception as e:
            yield f"识别失败：{type(e).__name__}: {e}"
            return
        if not res["text"]:
            yield (
                f"这张图片没有识别出文字或可描述的内容（{src.name}）。\n\n"
                "可能是纯色图、图标，或者分辨率太低。"
            )
            return

        # OCR 出来的是乱序碎片，要先整理成人能读的说明，
        # 直接把原文摆出来用户看不懂（表格左右栏会串在一起）
        tidy = ""
        if res["ocr"]:
            yield f"识别到 {len(res['ocr'])} 字，正在整理成可读的说明…"
            tidy = organize_ocr(res["ocr"], LLM)

        out = [f"### {src.name}", ""]
        out += [tidy] if tidy else []
        if not tidy and res["ocr"]:
            out += ["```text", res["ocr"], "```"]
        if res["caption"]:
            out += ["", "**图像理解**", "", res["caption"]]
        out += [
            "",
            "---",
            f"识别方式：{'文字识别 + 图像理解' if res['via'] == 'both' else ('文字识别' if res['via'] == 'ocr' else '图像理解')}",
        ]
        # 原文留着备查：整理有可能改错，用户要能对照
        if tidy and res["ocr"]:
            out += [
                "",
                "**原始识别文字（供核对）**",
                "",
                "```text",
                res["ocr"],
                "```",
            ]
        if also_ingest:
            out.append("\n（单张图片暂不入库，入库请用 Word/PDF 文档）")
        yield "\n".join(out)
        return

    yield f"正在读取 `{src.name}`（{size_kb} KB）…"

    q: queue.Queue = queue.Queue()
    sp = ingest_space(space_choice)

    def work() -> None:
        # 子线程不会自动继承 contextvars，当前空间要在这里重新设一次
        token = space_mod.set_current(sp)
        try:
            analyst = DocumentAnalyst(READER, LLM)
            out = analyst.analyze(str(dest), progress=lambda s: q.put(("p", s)))
            if also_ingest:
                from myagent.tools import execute_tool

                old = GATEWAY.mode
                GATEWAY.mode = "auto_approve"
                try:
                    extra = execute_tool("ingest_local_file", {"path": str(dest)})
                finally:
                    GATEWAY.mode = old
                out += f"\n\n---\n\n**同时入库**\n\n```\n{extra}\n```"
            q.put(("done", out))
        except Exception as e:  # noqa: BLE001 - 任何异常都要回传给界面
            q.put(("err", f"{type(e).__name__}: {e}"))
        finally:
            space_mod.reset_current(token)

    threading.Thread(target=work, daemon=True).start()

    while True:
        kind, payload = q.get()
        if kind == "p":
            yield f"⏳ {payload}"
        elif kind == "done":
            yield payload
            return
        else:
            yield f"**分析失败**：{payload}"
            return


def stats_fn():
    s = RAG.stats()
    allowed = [str(d) for d in READER.allowed_dirs]
    writable = [str(d) for d in [config.workspace_dir, *config.write_dirs]]
    lines = [
        f"知识库片段: {s['knowledge_chunks']}",
        f"记忆片段  : {s['memory_chunks']}",
        f"空间数量  : {s.get('space_count', 0)}",
    ]
    for sp in RAG.spaces():
        lines.append(f"  · {sp['label']}: {sp['chunks']} 段 / {sp['sources']} 个文件")
    lines += [
        f"数据库路径: {s['db_path']}",
        f"可读目录  : {', '.join(allowed)}",
        f"可写目录  : {', '.join(writable)}",
        f"支持格式  : {', '.join(READER.info()['allowed_ext'])}",
    ]
    return "\n".join(lines)


# ---------- 空间管理 ----------

def spaces_table(cur: str | None = None) -> str:
    """知识库 tab 里的空间一览（Markdown 表格）

    cur 由调用方显式传：Gradio 的回调线程拿不到下拉框的值，
    读 contextvars 只会得到默认的 "all"，标出来的"当前"是假的。
    不传就不标——顶部下拉本来已经显示了当前是哪个。
    """
    spaces = RAG.spaces()
    if not spaces:
        return "知识库还没有内容。去「文档入库」上传文件时会自动建立空间。"
    rows = ["| 空间 | 片段 | 文件 | 包含 |", "|---|---|---|---|"]
    for s in spaces:
        mark = " ← 当前" if cur and s["name"] == cur else ""
        files = "、".join(s["files"][:4]) or "—"
        if len(s["files"]) > 4:
            files += f" 等 {len(s['files'])} 个"
        rows.append(f"| {s['label']}{mark} | {s['chunks']} | {s['sources']} | {files} |")
    return "\n".join(rows)


def rename_space_fn(old_choice: str, new_name: str):
    """重命名空间。老名字从下拉来，新名字从文本框来。"""
    old = _space_from_choice(old_choice)
    new = (new_name or "").strip()
    if not old or not new:
        msg = "请选择要改的空间，并填写新名字"
        return msg, spaces_table(), gr.update(), gr.update(), gr.update()
    try:
        existing = {s["name"] for s in RAG.spaces()}
        merged = space_mod.normalize(new) in existing
        n = RAG.rename_space(old, new)
    except Exception as e:
        return f"重命名失败：{e}", spaces_table(), gr.update(), gr.update(), gr.update()
    if n == 0:
        msg = f"空间「{space_mod.label(old)}」里没有内容，无需重命名"
        return msg, spaces_table(), gr.update(), gr.update(), gr.update()
    filter_opts = space_filter_choices()
    manage_opts = space_choices()
    new_norm = space_mod.normalize(new)
    val = next((o for o in filter_opts if _space_from_choice(o) == new_norm), ALL_CHOICE)
    tail = "（目标空间已存在，内容合并过去了）" if merged else ""
    return (
        f"✅ 已把「{space_mod.label(old)}」改名为「{space_mod.label(new_norm)}」，"
        f"共 {n} 段{tail}",
        spaces_table(),
        gr.update(choices=filter_opts, value=val),
        gr.update(choices=manage_opts, value=None),
        gr.update(choices=manage_opts, value=None),
    )


def delete_space_fn(choice: str, confirm: bool):
    """删除空间。必须勾选确认——这是不可撤销的。"""
    sp = _space_from_choice(choice)
    if not sp:
        return "请选择要删除的空间", spaces_table(), gr.update(), gr.update(), gr.update()
    if not confirm:
        return (
            "请先勾选「我确认删除」，删掉的内容无法恢复",
            spaces_table(),
            gr.update(),
            gr.update(),
            gr.update(),
        )
    n = RAG.delete_space(sp)
    filter_opts = space_filter_choices()
    manage_opts = space_choices()
    return (
        f"已删除空间「{space_mod.label(sp)}」的 {n} 段内容",
        spaces_table(),
        gr.update(choices=filter_opts, value=ALL_CHOICE),
        gr.update(choices=manage_opts, value=None),
        gr.update(choices=manage_opts, value=None),
    )


def save_style(style: str):
    os.environ["STYLE_PROMPT"] = style.strip()
    # 风格是进程级设置，但状态挂在每个实例上，逐个同步；
    # 之后新建的会话由 Agent.__init__ 从环境变量继承，不用再管
    POOL.each(lambda a: (setattr(a, "style_prompt", style.strip()), a.reset()))
    return "✅ 风格已应用（仅影响措辞，不影响工具调用）"


# ---------- 模型选择 ----------

def _header_md() -> str:
    """页面顶部的当前模型一行，切换后跟着刷新"""
    return f"当前模型：`{LLM.name}`　·　换模型去「模型」标签页（本地 Ollama 免费，也可填自己的云端密钥）"


def _status_md() -> str:
    head = f"**当前模型**：`{LLM.name}`\n\n"
    body = settings.describe(config).replace("\n", "  \n")
    warn = ""
    if STARTUP_ERR:
        warn = f"\n\n⚠️ 启动时配置有问题：{STARTUP_ERR}"
    if config.backend == "api":
        warn += f"\n\n密钥保存在 `{config.settings_file}`（仅本机，不进代码库）"
    memo = settings.remembered_providers(config.data_dir)
    if memo:
        names = "、".join(providers.label(pid) for pid in memo)
        warn += f"\n\n🔑 已记住 {len(memo)} 家厂商的密钥：{names}（点对应卡片会自动带回，不用重填）"
    return head + body + warn


def model_status_fn():
    return _status_md()


def _key_hint(pid: str) -> tuple[object, str]:
    """这家厂商是否有记住的密钥：有就填回输入框（密码框显示为圆点），并给一句话。"""
    rec = settings.remembered(config.data_dir, pid) or {}
    k = (rec.get("api_key") or "").strip()
    if k:
        return gr.update(value=k), f"已记住你的密钥（{settings.mask(k)}），不用重填"
    return gr.update(value=""), ""


def on_provider_change(pid: str):
    """切厂商：把模型名、接口地址、视觉模型、说明一起换掉，并清掉快速选择。

    清快速选择是必须的：用户点了「智谱」的卡片后又去高级设置切到 Kimi，
    卡片上还亮着智谱会让两张配置互相矛盾。
    """
    p = providers.get(pid)
    if p is None:
        empty = gr.update()
        return empty, empty, empty, empty, empty, empty
    models = [(m, m) for m in p.models]
    note = f"**{p.name}**"
    if p.note:
        note += "\n\n" + p.note
    if p.key_url:
        note += f"\n\n密钥申请：{p.key_url}"
    key_upd, _ = _key_hint(pid)
    return (
        gr.update(choices=models, value=(p.models[0] if p.models else "")),
        gr.update(value=p.base_url),
        gr.update(value=note),
        gr.update(value=(p.vision_models[0] if p.vision_models else "")),
        gr.update(value=None),  # 快速选择卡片取消点亮
        key_upd,
    )


def pick_model_fn(card: str | None):
    """快速选择卡片：一张卡片 = 厂商 + 模型，点一下把整张配置表填好。

    直接填所有字段而不是只切厂商再靠联动——联动会把模型名重置成
    该厂商的第一个，卡片选的型号就丢了。
    """
    empty = gr.update()
    if not card:
        return empty, empty, empty, empty, empty, "", empty
    pid, _, model = card.partition("::")
    p = providers.get(pid)
    if not p or not model:
        return empty, empty, empty, empty, empty, "", empty
    key_upd, hint = _key_hint(pid)
    if p.need_key:
        step = (
            "密钥已记住，点「测试连接」→「保存并启用」即可。"
            if hint
            else f"在下面粘贴你的密钥（申请：{p.key_url}）→ 点「测试连接」→ 点「保存并启用」。"
        )
    else:
        step = "本地模型不需要密钥，直接点下方「保存并启用」。"
    tip = f"**已选 {p.name} · {model}**。下一步：{step}"
    if hint:
        tip += f"\n\n✅ {hint}"
    return (
        pid,
        gr.update(choices=[(m, m) for m in p.models], value=model),
        p.base_url,
        p.note,
        (p.vision_models[0] if p.vision_models else ""),
        tip,
        key_upd,
    )


def _tmp_cfg(pid: str, model: str, key: str, base_url: str, vision: str):
    """用界面上填的值造一份临时配置，用于测试连接（不落盘）"""
    from types import SimpleNamespace

    p = providers.get(pid)
    if p and p.kind == "local":
        return SimpleNamespace(
            backend="ollama",
            provider=pid,
            model=model.strip() or p.models[0],
            ollama_host=(base_url or "").strip() or p.base_url,
            num_ctx=config.num_ctx,
            vision_model=(vision or "").strip(),
            api_key="",
            base_url="",
        )
    return SimpleNamespace(
        backend="api",
        provider=pid,
        model=(model or "").strip(),
        api_key=(key or "").strip(),
        base_url=(base_url or "").strip() or (p.base_url if p else ""),
        vision_model=(vision or "").strip(),
        ollama_host="",
    )


def _effective_key(pid: str, key: str) -> str:
    """界面留空时，用这家厂商自己上次保存的密钥。

    以前只在「当前生效且是云端模式」时才沿用，于是切到本地模型再切回来，
    密钥就找不到了，用户被迫重新粘贴。现在按厂商分别记：
    deepseek 的 key 只给 deepseek 用，不会被带到达摩院那边去。
    """
    k = (key or "").strip()
    if k:
        return k
    if pid == getattr(config, "provider", "") and config.backend == "api":
        cur = (config.api_key or "").strip()
        if cur:
            return cur
    return (settings.remembered(config.data_dir, pid).get("api_key") or "").strip()


def test_model_fn(pid: str, model: str, key: str, base_url: str, vision: str):
    key = _effective_key(pid, key)
    ok, why = settings.validate(pid, model, key, base_url)
    if not ok:
        return f"❌ {why}"
    try:
        candidate = build_llm(_tmp_cfg(pid, model, key, base_url, vision))
    except Exception as e:
        return f"❌ 配置有误：{e}"
    ok, msg = ping(candidate, check_tools=True)
    return ("✅ " if ok else "❌ ") + msg


def _activate(new_llm) -> None:
    """把新模型接到正在运行的所有组件上，不用重启服务"""
    global LLM
    LLM = new_llm
    READER.vision = new_llm
    set_runtime(llm=new_llm, reader=READER)
    # 已存在的会话逐个换模型并清空上下文（换了模型，旧上下文多半对不上）
    POOL.each(lambda a: (setattr(a, "llm", new_llm), a.reset()))


def apply_model_fn(pid: str, model: str, key: str, base_url: str, vision: str):
    global STARTUP_ERR
    key = _effective_key(pid, key)
    ok, why = settings.validate(pid, model, key, base_url)
    if not ok:
        return f"❌ {why}"

    old = settings.load(config.data_dir)  # 用于失败回滚

    try:
        settings.save(config.data_dir, pid, model, key, base_url, vision)
        if not settings.apply_to(config):
            raise RuntimeError("设置写入后读取失败，请检查数据目录权限")
        new_llm = build_llm(config)
    except Exception as e:
        _rollback(old)
        return f"❌ 没有切换，当前仍是 {LLM.name}：{e}"

    _activate(new_llm)
    STARTUP_ERR = ""
    return f"✅ 已切换到 `{new_llm.name}`，下一次提问就生效（对话上下文已清空）\n\n" + _status_md()


def _rollback(old: dict) -> None:
    """保存失败时回到上一份设置，避免"文件写了一半、内存里还是旧的"这种半死状态"""
    if old:
        settings.save(
            config.data_dir,
            old.get("provider", ""),
            old.get("model", ""),
            old.get("api_key", ""),
            old.get("base_url", ""),
            old.get("vision_model", ""),
        )
    else:
        settings.clear(config.data_dir)
    try:
        settings.apply_to(config)
        _activate(build_llm(config))
    except Exception:
        pass


def clear_model_fn():
    """清除界面保存的配置，回到 .env / 默认值"""
    removed = settings.clear(config.data_dir)
    for k, v in ENV_BASELINE.items():
        setattr(config, k, v)
    try:
        _activate(build_llm(config))
        note = "✅ 已清除界面配置，回到 .env 里的设置"
    except Exception as e:
        _activate(UnavailableLLM(str(e)))
        note = f"配置已清除，但 .env 里的设置也不能用：{e}"
    if not removed:
        note = "本来就没有保存过界面配置，已按 .env 重新加载"
    return note + "\n\n" + _status_md()


def reset_all_chats() -> str:
    """把所有存活会话的上下文清掉（API 的 /reset 用）。"""
    n = POOL.each(lambda a: a.reset())
    return f"已清空 {n} 个会话的上下文"


def sync_space(choice: str):
    """检索范围下拉变化时：更新说明行，不跨对话持久化。

    范围只是当前对话的一个按需过滤开关，不该变成所有新对话的全局默认。
    """
    sp = _space_from_choice(choice) or ALL_SPACE
    token = space_mod.set_current(sp)
    try:
        return space_brief(sp)
    finally:
        space_mod.reset_current(token)


def refresh_space_ui():
    """刷新空间下拉选项和说明。

    暂时没有调用点：入库/改名/删除各自返回自己的 gr.update 更直接。
    留着是因为「手动刷新整个空间 UI」这个动作迟早要用（比如外部 API
    改了空间，界面要跟上），而且它只依赖公共函数，不会被误删。
    """
    opts = space_filter_choices()
    cur = default_space()
    val = next((o for o in opts if _space_from_choice(o) == cur), ALL_CHOICE)
    token = space_mod.set_current(cur)
    try:
        brief = space_brief(cur)
    finally:
        space_mod.reset_current(token)
    return gr.update(choices=opts, value=val), brief




# ---------- 界面 ----------

CSS_PATH = str(Path(__file__).resolve().parent / "assets" / "app.css")

# 左侧导航：key 既是 Radio 的 value，也是页面 Column 的键
NAV_ITEMS = [
    ("chat", "对话"),
    ("docs", "文档"),
    ("kb", "知识库"),
    ("settings", "设置"),
]
PAGE_KEYS = [k for k, _ in NAV_ITEMS]

THEME = gr.themes.Soft(
    primary_hue="stone",
    neutral_hue="stone",
    radius_size=gr.themes.sizes.radius_lg,
    # 显式列中文字体：Gradio 默认会去 Google Fonts 拉 Inter，
    # 断网或公司网络拦 CDN 时会白屏等超时，本地工具不该有这种依赖
    font=[
        "-apple-system",
        "BlinkMacSystemFont",
        "Segoe UI",
        "Microsoft YaHei",
        "sans-serif",
    ],
)

_init_opts = space_filter_choices()
_init_cur = default_space()


def boot_conv():
    """页面打开时：把最近一个对话铺出来，没有就留空（等第一句话再建文件）"""
    opts = conv_choices()
    if not opts:
        return [], gr.update(choices=[]), "", "新对话"
    cid = opts[0][1]
    return STORE.load(cid), gr.update(choices=opts, value=cid), cid, STORE.title_of(cid)


def goto_chat():
    """切回对话页并把导航选中项同步过去"""
    return [gr.update(visible=(k == "chat")) for k in PAGE_KEYS] + [
        gr.update(value="chat")
    ]


with gr.Blocks(title="XY", fill_width=True) as demo:
    with gr.Row(elem_id="xy-shell", equal_height=False):
        # ================= 左栏：导航 + 历史对话 =================
        with gr.Column(scale=0, min_width=252, elem_id="xy-sidebar"):
            gr.Markdown("# XY\n能自己动手办事的本地助手", elem_id="xy-logo")
            new_btn = gr.Button(
                "＋ 新建对话", variant="primary", size="sm", elem_id="xy-new"
            )

            nav = gr.Radio(
                choices=[(label, key) for key, label in NAV_ITEMS],
                value="chat",
                show_label=False,
                container=False,
                elem_id="xy-nav",
            )

            gr.Markdown("历史对话", elem_id="xy-side-title")
            conv_list = gr.Radio(
                choices=conv_choices(),
                value=None,
                show_label=False,
                container=False,
                elem_id="xy-conv-list",
            )
            conv_state = gr.State("")

            with gr.Accordion("管理当前对话", open=False):
                conv_title_tb = gr.Textbox(
                    label="标题", lines=1, max_lines=1, placeholder="选中对话后可改"
                )
                conv_rename_btn = gr.Button("保存标题", size="sm")
                conv_reset_btn = gr.Button("只清空内容（保留标题）", size="sm")
                conv_del_ck = gr.Checkbox(label="确认删除，无法恢复", value=False)
                conv_del_btn = gr.Button("删除这个对话", variant="stop", size="sm")
                mgmt_out = gr.Markdown()

            with gr.Column(elem_id="xy-side-foot"):
                space_dd = gr.Dropdown(
                    label="检索范围",
                    choices=_init_opts,
                    value=next(
                        (o for o in _init_opts if _space_from_choice(o) == _init_cur),
                        None,
                    ),
                    allow_custom_value=True,
                )
                side_model = gr.Markdown(f"模型 · `{LLM.name}`", elem_id="xy-side-model")

        # ================= 主区：当前页面 =================
        with gr.Column(scale=1, elem_id="xy-main"):
            # ---------- 对话 ----------
            with gr.Column(visible=True) as page_chat:
                space_note = gr.Markdown(
                    space_brief(_init_cur), elem_classes=["page-head"]
                )
                chatbot = gr.Chatbot(
                    show_label=False, height=520, elem_id="xy-chat"
                )
                with gr.Row(elem_id="xy-input-row"):
                    msg_box = gr.Textbox(
                        # lines 必须是 1：Gradio 6 的键盘规则是「单行时 Enter 发送、
                        # 多行时 Enter 换行（要 Shift+Enter 才发送）」。原来写 lines=2，
                        # 输入框一打开就是多行，按 Enter 只会换行，看起来像发送坏了。
                        # max_lines 让内容变长时自动撑高，不挤成一行。
                        placeholder="说个目标，比如：帮我总结知识库里关于 XX 的内容",
                        scale=5,
                        show_label=False,
                        lines=1,
                        max_lines=6,
                        elem_id="xy-msg",
                    )
                    send_btn = gr.Button(
                        "发送", variant="primary", scale=0, min_width=76
                    )
                gr.Markdown(
                    "Enter 发送 · Shift+Enter 换行", elem_classes=["chat-hint"]
                )

            # ---------- 文档 ----------
            with gr.Column(visible=False) as page_docs:
                gr.Markdown(
                    "## 文档分析\n"
                    "上传文档直接给重点：一句话结论、核心要点、关键信息、需要注意的事。"
                    "文档里的截图和图表也会一起识别。\n\n"
                    "也可以直接传一张图片（png / jpg），单独做文字识别和图像理解。",
                    elem_classes=["page-head"],
                )
                an_file = gr.File(
                    label="选择文档或图片",
                    file_types=[
                        ".txt",
                        ".md",
                        ".pdf",
                        ".docx",
                        ".doc",
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".bmp",
                        ".webp",
                    ],
                )
                an_ingest = gr.Checkbox(
                    label="同时存入知识库（之后可以在对话里追问细节）", value=False
                )
                an_btn = gr.Button("开始分析", variant="primary")
                an_out = gr.Markdown()

                gr.Markdown("---")

                gr.Markdown(
                    "## 文档入库\n"
                    "解析、切片、向量化后存进本地知识库，之后可以反复追问。"
                    "文档会落到左栏选中的**检索范围**；选「全部空间」时存入「通用」空间。"
                    "同一项目的资料放一个空间，不同项目的同名词不会互相干扰。\n\n"
                    "只想要一份文档的重点，用上面的「文档分析」；"
                    "想把资料长期沉淀，用这里。",
                    elem_classes=["page-head"],
                )
                file_input = gr.File(
                    label="选择文件",
                    file_types=[".txt", ".md", ".pdf", ".docx", ".doc"],
                )
                ingest_btn = gr.Button("解析入库", variant="primary")
                ingest_out = gr.Textbox(label="结果", lines=6)

            # ---------- 知识库 ----------
            with gr.Column(visible=False) as page_kb:
                gr.Markdown(
                    "## 知识库\n"
                    "按空间（项目）分区。默认「全部空间」不过滤；只在左栏选中某个空间时，"
                    "对话检索才限定到它，避免「系统架构」这类同名词被打到另一个项目的段落挤掉。",
                    elem_classes=["page-head"],
                )
                kb_table = gr.Markdown(spaces_table())
                stats_btn = gr.Button("刷新状态", size="sm")
                stats_out = gr.Textbox(label="状态", lines=8)

                with gr.Accordion("管理空间（改名 / 删除）", open=False):
                    with gr.Row():
                        rename_dd = gr.Dropdown(
                            label="要改名的空间", choices=space_choices(), scale=2
                        )
                        rename_tb = gr.Textbox(label="新名字", scale=2)
                        rename_btn = gr.Button("改名", scale=1)
                    with gr.Row():
                        del_dd = gr.Dropdown(
                            label="要删除的空间", choices=space_choices(), scale=2
                        )
                        del_ck = gr.Checkbox(label="我确认删除，无法恢复", scale=2)
                        del_btn = gr.Button("删除", variant="stop", scale=1)
                    mgmt_space_out = gr.Markdown()

            # ---------- 设置 ----------
            with gr.Column(visible=False) as page_settings:
                gr.Markdown("## 模型", elem_classes=["page-head"])
                gr.Markdown(
                    "换模型不用改代码、不用重启。在「快速选择」里点一张卡片就配好；"
                    "密钥每家只填一次，之后点回这家卡片会自动带回。\n\n"
                    "密钥保存在本地数据目录的 `settings.json` 里（不进代码库），"
                    "界面只显示掩码。本地 Ollama 不需要密钥。"
                )
                model_now = gr.Markdown(_status_md())

                pick = gr.Radio(
                    choices=[
                        (card, f"{pid}::{model}")
                        for pid, model, card in providers.RECOMMENDED
                    ],
                    label="快速选择（点一下自动配好）",
                    show_label=True,
                )
                pick_note = gr.Markdown()

                _memo = settings.remembered_providers(config.data_dir)
                key_tb = gr.Textbox(
                    label="API 密钥（每家只填一次，之后点卡片自动带回）",
                    type="password",
                    value=(
                        settings.remembered(config.data_dir, config.provider).get(
                            "api_key"
                        )
                        or ""
                    ),
                    placeholder=(
                        f"已记住：{'、'.join(providers.label(p) for p in _memo)}"
                        if _memo
                        else "本地模型不需要；云端模型粘贴你自己的密钥，保存后下次自动带回"
                    ),
                )

                with gr.Accordion(
                    "高级设置（手动选厂商、填任意模型名、改接口地址）", open=False
                ):
                    prov_dd = gr.Dropdown(
                        label="模型厂商",
                        choices=providers.choices(),
                        value=(
                            config.provider
                            if providers.get(config.provider)
                            else "ollama"
                        ),
                    )
                    prov_note = gr.Markdown(
                        (providers.get(config.provider) or providers.get("ollama")).note
                    )
                    model_dd = gr.Dropdown(
                        label="模型名（下拉里是常用值，也可以直接输入任意名字）",
                        choices=[
                            (m, m)
                            for m in (
                                (
                                    providers.get(config.provider)
                                    or providers.get("ollama")
                                ).models
                            )
                        ],
                        value=config.model,
                        allow_custom_value=True,
                    )
                    url_tb = gr.Textbox(
                        label="接口地址",
                        value=(
                            config.base_url
                            if config.backend == "api"
                            else config.ollama_host
                        ),
                    )
                    vis_tb = gr.Textbox(
                        label="视觉模型（可留空 = 只用 OCR 读图里的文字）",
                        value=config.vision_model,
                        placeholder="例如 glm-5.3-flash；留空则不做图像理解",
                    )

                with gr.Row():
                    test_btn = gr.Button("测试连接")
                    apply_btn = gr.Button("保存并启用", variant="primary")
                    clear_btn = gr.Button("清除配置")
                model_out = gr.Markdown()

                gr.Markdown("---")

                gr.Markdown("## 回复风格", elem_classes=["page-head"])
                gr.Markdown(
                    "风格只影响措辞语气，不会改变 Agent 的工具调用行为和安全策略。"
                )
                style_box = gr.Textbox(
                    label="风格描述",
                    placeholder="例如：像一位严谨的技术编辑，回答简洁、先给结论",
                    lines=4,
                )
                style_btn = gr.Button("应用风格")
                style_out = gr.Textbox(label="结果")

    # ================= 事件绑定 =================

    # ---- 导航：Radio 的选中态天然就是"当前页"，不用自己管高亮 ----
    nav.input(
        lambda page: [gr.update(visible=(k == page)) for k in PAGE_KEYS],
        nav,
        [page_chat, page_docs, page_kb, page_settings],
        api_visibility="private",
    )

    # ---- 会话 ----
    new_btn.click(
        new_conv,
        None,
        [chatbot, conv_title_tb, conv_list, conv_state, space_dd, space_note],
        api_visibility="private",
    ).then(
        goto_chat,
        None,
        [page_chat, page_docs, page_kb, page_settings, nav],
        api_visibility="private",
    )
    # 用 .input 而不是 .change：chat_fn 每轮都会更新 conv_list 的 choices/value，
    # 用 .change 会被程序设值触发，把刚聊的内容又按磁盘历史刷回去
    conv_list.input(
        switch_conv,
        conv_list,
        [chatbot, conv_title_tb],
        api_visibility="private",
    )
    conv_rename_btn.click(
        rename_conv,
        [conv_state, conv_title_tb],
        [mgmt_out, conv_list],
        api_visibility="private",
    )
    conv_reset_btn.click(
        reset_chat,
        conv_state,
        [chatbot, mgmt_out, conv_state],
        api_visibility="private",
    )
    conv_del_btn.click(
        delete_conv,
        [conv_state, conv_del_ck],
        [mgmt_out, conv_list, conv_state, conv_del_ck, chatbot, conv_title_tb],
        api_visibility="private",
    )

    # ---- 对话 ----
    # api_name 必须显式写：同名函数绑两次，Gradio 会自动加 chat_fn_1 这种后缀，
    # API 文档页就变成一堆看不出用途的重复入口。
    send_btn.click(
        chat_fn,
        [msg_box, chatbot, space_dd, conv_state],
        [msg_box, chatbot, conv_list, conv_state],
        api_name="chat",
    )
    # 回车发送与按钮发送是同一个动作，不单独开一个端点
    msg_box.submit(
        chat_fn,
        [msg_box, chatbot, space_dd, conv_state],
        [msg_box, chatbot, conv_list, conv_state],
        api_visibility="private",
    )
    space_dd.change(sync_space, space_dd, space_note, api_visibility="private")

    # ---- 文档 ----
    an_btn.click(
        analyze_fn,
        [an_file, an_ingest, space_dd],
        an_out,
        api_name="analyze",
    )
    # 入库要顺带刷新「知识库」页的空间表格和两个管理下拉，所以绑在这里：
    # 那几个组件在上面已经创建好了（以前在 Tabs 里位置更早，会 NameError）
    ingest_btn.click(
        ingest_fn,
        [file_input, space_dd],
        [ingest_out, space_dd, kb_table, rename_dd, del_dd],
        api_name="ingest",
    )

    # ---- 知识库 ----
    stats_btn.click(stats_fn, None, stats_out, api_name="stats")
    rename_btn.click(
        rename_space_fn,
        [rename_dd, rename_tb],
        [mgmt_space_out, kb_table, space_dd, rename_dd, del_dd],
        api_name="space_rename",
    )
    del_btn.click(
        delete_space_fn,
        [del_dd, del_ck],
        [mgmt_space_out, kb_table, space_dd, rename_dd, del_dd],
        api_name="space_delete",
    )

    # ---- 设置：模型 ----
    pick.change(
        pick_model_fn,
        pick,
        [prov_dd, model_dd, url_tb, prov_note, vis_tb, pick_note, key_tb],
        api_visibility="private",
    )
    # 用 .input 而不是 .change：程序填值（点卡片）也会触发 .change，
    # 会把卡片选好的模型重置成该厂商第一个；.input 只在用户手动改时触发
    prov_dd.input(
        on_provider_change,
        prov_dd,
        [model_dd, url_tb, prov_note, vis_tb, pick, key_tb],
        api_name="provider_info",
    )
    test_btn.click(
        test_model_fn,
        [prov_dd, model_dd, key_tb, url_tb, vis_tb],
        model_out,
        api_name="test_model",
    )
    # 保存成功后刷新设置页状态和左栏的模型名，属于界面内部动作，不对外暴露
    apply_btn.click(
        apply_model_fn,
        [prov_dd, model_dd, key_tb, url_tb, vis_tb],
        model_out,
        api_name="apply_model",
    ).then(model_status_fn, None, model_now, api_visibility="private").then(
        lambda: f"模型 · `{LLM.name}`", None, side_model, api_visibility="private"
    )
    clear_btn.click(
        clear_model_fn, None, model_out, api_name="clear_model"
    ).then(model_status_fn, None, model_now, api_visibility="private").then(
        lambda: f"模型 · `{LLM.name}`", None, side_model, api_visibility="private"
    )

    # ---- 设置：风格 ----
    style_btn.click(save_style, style_box, style_out, api_name="save_style")

    # 页面打开时的初始化填充，属于界面内部动作，不对外暴露
    demo.load(
        boot_conv,
        None,
        [chatbot, conv_list, conv_state, conv_title_tb],
        api_visibility="private",
    )
    demo.load(stats_fn, None, stats_out, api_visibility="private")
    demo.load(model_status_fn, None, model_now, api_visibility="private")


def extra_app_kwargs() -> dict:
    """
    launch 时附加给内部 FastAPI 的参数。

    做成函数而不是常量：路由是 import 期注册的，但 desktop.py 在
    自己的线程里另调一次 launch，用函数保证两条启动路径拿到同一份
    最新路由，不会一边有一边没有。
    """
    return {"routes": api_module.all_routes()}


def ui_kwargs() -> dict:
    """界面外观参数。

    Gradio 6 把 theme / css_paths 从 Blocks() 挪到了 launch()，
    传在构造函数里只会收到一条警告然后被丢掉（页面看起来像没加载样式）。
    做成函数是为了让网页版和桌面版两条启动路径都用上同一份。
    """
    return {"theme": THEME, "css_paths": [CSS_PATH]}


if __name__ == "__main__":
    _port = int(os.getenv("WEB_PORT", 7860))
    try:
        demo.launch(
            server_name=os.getenv("WEB_HOST", "127.0.0.1"),
            server_port=_port,
            inbrowser=True,
            show_error=True,
            # 主题和样式只能在 launch 里传（Gradio 6 起）
            **ui_kwargs(),
            # 把 /api/v1 挂进 Gradio 内部那个 FastAPI（它就是 fastapi.FastAPI 子类）
            app_kwargs=extra_app_kwargs(),
            # 底部只留 "built with Gradio"，藏掉「Use via API / 设置 / 运行历史」：
            # 那个页面是给程序调用的接口文档，普通用户点进去只会看到一堆函数名。
            # 端点本身照旧可用，用法见 README「HTTP API」一节。
            footer_links=["gradio"],
        )
        # 对外接口的入口提示：不给出来，用户不知道 token 在哪、文档在哪
        if api_module.auth_enabled():
            print()
            print(f"[对外接口] 已就绪：http://127.0.0.1:{_port}/api/v1")
            print(f"           接口文档：http://127.0.0.1:{_port}/api/v1/docs")
            print(f"           Token   ：{api_module.api_token()}")
            print("           （也保存在数据目录的 api_token.txt 里；")
            print("            不想鉴权可设 API_AUTH=off，仅建议在本机使用）")
    except OSError as e:
        # 端口被占用时 gradio 抛的是英文堆栈，用户看不懂也找不到原因。
        # 这里给一句能照着做的话，而不是让 Python 栈糊满窗口。
        low = str(e).lower()
        if "empty port" in low or "address already in use" in low or "10048" in low:
            print()
            print(f"[启动失败] 端口 {_port} 已被占用，网页起不来。")
            print(f"  1) 如果 XY 已经在跑，直接打开 http://127.0.0.1:{_port} 即可")
            print(f"  2) 要用别的端口：先执行 set WEB_PORT=7861，再重新启动")
            print(f"  3) 想知道是谁占着：netstat -ano | findstr :{_port}")
            raise SystemExit(2)
        raise
